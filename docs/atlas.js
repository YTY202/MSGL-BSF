"use strict";
const $ = id => document.getElementById(id);
const norm = s => s.trim().normalize("NFKC").toLowerCase().replace(/[’']/g, "'");
const num = n => n.toLocaleString("en-US");
const fmt = v => v !== 0 && v < .0001 ? v.toExponential(3) : v > .99995 && v < 1 ? v.toPrecision(9) : v.toFixed(5);
const size = 10, cache = new Map();
let datasetKey, data, sizes, scores, known, order;
let datasetRows = [], filtered = [], current = null, view = "table", page = 0;
const score = (d, m) => scores.getFloat64(8 * (m * sizes.d + d), true);
const label = (k, i) => data[k][i][0] + " [" + data[k][i][1] + "]";
const state = k => k === null ? "Not supplied" : k ? "Recorded" : "Unrecorded";

function el(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

function searchTerm(k) {
  const value = norm($(k).value);
  if (!value) return null;
  const exact = order[k].filter(i => data[k][i].slice(0, 2).some(n => norm(n) === value) || norm(label(k, i)) === value);
  const hits = exact.length ? exact : order[k].filter(i => norm(label(k, i)).includes(value));
  if (hits.length === 1) return hits[0];
  throw {k, hits, text: hits.length ? "Multiple matches. Select the intended entry." : "No matching entry in " + window.DBGCDatasets[datasetKey].name + ". Try a name or database ID."};
}

function populate(k) {
  $("b" + k).replaceChildren(new Option("Select an entry", ""));
  for (const i of order[k]) $("b" + k).add(new Option(label(k, i), i));
  $(k + "s").replaceChildren();
}

function choices(k) {
  const q = norm($(k).value);
  $(k + "s").replaceChildren();
  if (q) for (const i of order[k].filter(i => norm(label(k, i)).includes(q)).slice(0, 36)) $(k + "s").append(new Option(label(k, i), label(k, i)));
}

function submit() {
  $("message").textContent = "";
  $("matches").replaceChildren();
  try {
    const d = searchTerm("d"), m = searchTerm("m");
    if (d === null && m === null) throw {text: "Enter a disease, a metabolite, or both."};
    current = {d, m};
    datasetRows = [];
    for (let i = d ?? 0; i < (d === null ? sizes.d : d + 1); i++) for (let j = m ?? 0; j < (m === null ? sizes.m : m + 1); j++)
      datasetRows.push({d: i, m: j, s: score(i, j), known: known === null || (data.labelCoverage && !data.labelCoverage.includes(i)) ? null : known.has(i * sizes.m + j)});
    datasetRows.sort((a, b) => b.s - a.s || a.d - b.d || a.m - b.m);
    $("record").value = "all";
    $("minimum").value = "0";
    view = "table";
    $("results").hidden = false;
    apply();
  } catch (error) {
    current = null;
    datasetRows = [];
    filtered = [];
    $("results").hidden = true;
    $("message").textContent = error.text || error.message;
    for (const i of (error.hits || []).slice(0, 20)) {
      const button = el("button", label(error.k, i));
      button.onclick = () => { $(error.k).value = label(error.k, i); submit(); };
      $("matches").append(button);
    }
  }
}

function apply() {
  const min = Number($("minimum").value);
  page = 0;
  filtered = $("minimum").validity.valid ? datasetRows.filter(r => r.s >= min && (known === null || $("record").value === "all" || r.known === ($("record").value === "yes"))) : [];
  render();
}

function title() { return ["d", "m"].filter(k => current[k] !== null).map(k => data[k][current[k]][0]).join(" × "); }

function table(list) {
  const table = el("table"), head = table.createTHead().insertRow();
  for (const text of ["Disease", "Metabolite", "Model score", "Record"]) head.append(el("th", text));
  const body = table.createTBody();
  for (const r of list) {
    const tr = body.insertRow();
    for (const k of ["d", "m"]) {
      const item = data[k][r[k]], td = tr.insertCell();
      let detail = "";
      if (datasetKey === "smdd") detail = item[2] || "";
      else detail = k === "m" ? "SMILES · " + item[2] : "MeSH DAG · " + (data.tree[r.d].join(", ") || "—");
      if (detail) {
        const details = el("details");
        details.append(el("summary", item[0]), el("small", detail));
        td.append(details);
      } else td.append(el("span", item[0]));
      td.append(el("small", item[1]));
    }
    tr.insertCell().textContent = fmt(r.s);
    const badge = el("span", state(r.known));
    badge.className = "state" + (r.known === true ? " y" : "");
    tr.insertCell().append(badge);
  }
  $("content").append(table);
}

function save(blob, name) {
  const url = URL.createObjectURL(blob), link = el("a");
  link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function network(list) {
  const xml = "http://www.w3.org/2000/svg", svg = document.createElementNS(xml, "svg");
  const height = Math.max(145, list.length * 46 + 44);
  svg.setAttribute("viewBox", "0 0 750 " + height);
  svg.setAttribute("xmlns", xml); svg.setAttribute("class", "graph"); svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", window.DBGCDatasets[datasetKey].name + ": " + title());
  const add = (tag, attrs, text, parent = svg) => {
    const node = document.createElementNS(xml, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    parent.append(node); return node;
  };
  const text = (x, y, value, anchor = "start", fill = "#203b50", font = 15, parent = svg) => add("text", {x, y, "text-anchor": anchor, fill, "font-size": font, "font-family": "Arial,sans-serif"}, value, parent);
  const trim = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;
  add("rect", {width: "100%", height: "100%", fill: "#f6fafb"});
  const k = current.d !== null ? "d" : "m", other = k === "d" ? "m" : "d", hub = data[k][current[k]][0], hy = height / 2 - 10;
  for (const [j, r] of list.entries()) {
    const y = list.length === 1 ? hy : 26 + j * 46;
    const attrs = {d: "M 190 " + hy + " C 285 " + hy + " 285 " + y + " 384 " + y, fill: "none", stroke: r.known === true ? "#247d70" : "#8392a5", "stroke-width": 2};
    if (r.known === false) attrs["stroke-dasharray"] = "5 4";
    add("path", attrs);
  }
  add("circle", {cx: 190, cy: hy, r: 23, fill: "#173f54", stroke: "#b6d8d8", "stroke-width": 5});
  text(190, hy + 5, k === "d" ? "D" : "M", "middle", "#fff");
  text(190, hy + 48, trim(hub, 39), "middle");
  for (const [j, r] of list.entries()) {
    const y = list.length === 1 ? hy : 26 + j * 46, group = add("g", {}), name = data[other][r[other]][0];
    add("title", {}, name + " · " + fmt(r.s) + " · " + state(r.known), group);
    add("circle", {cx: 384, cy: y, r: 7, fill: r.known === true ? "#247d70" : "#8392a5"}, undefined, group);
    text(401, y - 1, trim(name, 43), "start", "#193b49", 15, group);
    text(401, y + 16, fmt(r.s) + (r.known === null ? "" : " · " + state(r.known)), "start", "#526777", 14, group);
  }
  const box = el("div"); box.className = "graphbox"; box.append(svg);
  const foot = el("div"); foot.className = "graphFoot";
  foot.append(el("span", known === null ? "Current page · Predicted associations" : "Current page · Green: recorded · Dashed: unrecorded"));
  const exportBtn = el("button", "Save SVG");
  exportBtn.onclick = () => save(new Blob([new XMLSerializer().serializeToString(svg)], {type: "image/svg+xml"}), "MSGL–BSF-" + datasetKey + "-network.svg");
  foot.append(exportBtn); $("content").append(box, foot);
}

function stats() {
  const box = el("div"); box.className = "statBox";
  box.append(el("h3", "Score distribution"));
  if (known !== null) {
    const n = filtered.filter(r => r.known).length;
    box.append(el("p", num(n) + " Recorded · " + num(filtered.filter(r => r.known === false).length) + " Unrecorded"));
  } else box.append(el("p", num(filtered.length) + " scored associations"));
  const bins = [0, 0, 0, 0, 0];
  for (const r of filtered) bins[Math.min(4, Math.floor(r.s * 5))]++;
  for (const [i, value] of bins.entries()) {
    const line = el("div"); line.className = "statLine";
    const bar = el("i"); bar.style.width = 100 * value / Math.max(...bins, 1) + "%";
    line.append(el("span", "[" + (i / 5).toFixed(1) + ", " + ((i + 1) / 5).toFixed(1) + (i === 4 ? "]" : ")")), bar, el("b", num(value)));
    box.append(line);
  }
  $("content").append(box);
}

function render() {
  if (!current) return;
  $("content").replaceChildren(); $("query").textContent = title();
  $("result-dataset").textContent = window.DBGCDatasets[datasetKey].name;
  $("counts").textContent = num(filtered.length) + " / " + num(datasetRows.length) + " associations";
  for (const button of document.querySelectorAll("[data-view]")) button.setAttribute("aria-pressed", String(button.dataset.view === view));
  const list = filtered.slice(page * size, (page + 1) * size);
  if (!list.length) { const p = el("p", "No results for these filters."); p.className = "empty"; $("content").append(p); }
  else if (view === "table") table(list);
  else if (view === "graph") network(list);
  else stats();
  $("pager").hidden = view === "stats" || filtered.length <= size;
  $("prev").disabled = page === 0; $("next").disabled = (page + 1) * size >= filtered.length;
  $("pages").textContent = page + 1 + " / " + Math.ceil(filtered.length / size);
  $("csv").disabled = !filtered.length;
}

function examples(k, preferred) {
  const ids = [];
  for (const name of preferred) {
    const index = data[k].findIndex(item => norm(item[0]) === norm(name));
    if (index >= 0 && !ids.includes(index)) ids.push(index);
  }
  for (const index of order[k]) { if (ids.length >= 3) break; if (!ids.includes(index)) ids.push(index); }
  const target = $(k === "d" ? "disease-examples" : "metabolite-examples"); target.replaceChildren();
  for (const i of ids.slice(0, 3)) {
    const button = el("button", data[k][i][0]); button.type = "button";
    button.onclick = () => { $(k).value = label(k, i); $(k === "d" ? "m" : "d").value = ""; submit(); };
    target.append(button);
  }
  return ids[0];
}

function selectDataset(key) {
  const selected = window.DBGCDatasets[key];
  if (!selected) return;
  if (!cache.has(key)) {
    const bytes = Uint8Array.from(atob(selected.encoded), char => char.charCodeAt(0));
    if (bytes.byteLength !== selected.data.d.length * selected.data.m.length * 8) throw Error("Prediction matrix dimensions do not match the selected dataset.");
    cache.set(key, new DataView(bytes.buffer));
  }
  datasetKey = key; data = selected.data; sizes = {d: data.d.length, m: data.m.length}; scores = cache.get(key);
  known = data.known === null ? null : new Set(data.known);
  order = Object.fromEntries(["d", "m"].map(k => [k, data[k].map((_, i) => i).sort((a, b) => data[k][a][0].localeCompare(data[k][b][0], "en"))]));
  current = null; datasetRows = []; filtered = []; view = "table"; page = 0;
  for (const k of ["d", "m"]) { $(k).value = ""; populate(k); }
  $("dataset").value = key; $("dataset-name").textContent = selected.name;
  $("disease-count").textContent = num(key === "smdd" ? 205 : sizes.d); $("metabolite-count").textContent = num(key === "smdd" ? 876 : sizes.m);
  $("third-label").textContent = known === null ? "Scored pairs" : "Recorded pairs";
  $("third-count").textContent = num(key === "smdd" ? 3076 : known === null ? sizes.d * sizes.m : known.size);
  $("intro").textContent = key === "main" ? "MSGL–BSF method predicts metabolite-disease associations(MDAs) in the full benchmark dataset." : "MSGL–BSF method predicts metabolite-disease associations(MDAs) in the SMDD dataset.";
  $("record-filter").hidden = known === null; $("record-note").hidden = key !== "smdd";
  $("record").value = "all"; $("minimum").value = "0";
  const first = examples("d", ["Alzheimer's disease", "Parkinson's disease", "Celiac disease", "Essential hypertension"]);
  examples("m", ["D-Glucose", "Dopamine", "1-Methylhistidine", "L-Alanine"]);
  $("d").value = label("d", first); submit();
  const fragment = new URLSearchParams(location.hash.slice(1)); fragment.set("dataset", key);
  history.replaceState(null, "", "#" + fragment);
}

$("csv").onclick = () => {
  const quote = value => '"' + String(value).replaceAll('"', '""') + '"';
  const rows = [["Dataset", "Disease Name", "MeSH ID", "Metabolite Name", "HMDB ID", "Prediction score", "Recorded in supplied data"], ...filtered.map(r => [window.DBGCDatasets[datasetKey].name, ...data.d[r.d].slice(0, 2), ...data.m[r.m].slice(0, 2), r.s, r.known === null ? "Not supplied" : r.known ? "Yes" : "No"])];
  save(new Blob(["\uFEFF" + rows.map(row => row.map(quote).join(",")).join("\r\n")], {type: "text/csv;charset=utf-8"}), "MSGL–BSF-" + datasetKey + "-associations.csv");
};
for (const k of ["d", "m"]) {
  $(k).oninput = () => choices(k);
  $("b" + k).onchange = event => { if (event.target.value !== "") { $(k).value = label(k, Number(event.target.value)); $(k === "d" ? "m" : "d").value = ""; submit(); } };
}
$("form").onsubmit = event => { event.preventDefault(); submit(); };
document.querySelectorAll("[data-view]").forEach(button => button.onclick = () => { view = button.dataset.view; render(); });
$("record").onchange = apply; $("minimum").oninput = apply;
$("prev").onclick = () => { if (page > 0) { page--; render(); } };
$("next").onclick = () => { if ((page + 1) * size < filtered.length) { page++; render(); } };
$("dataset").onchange = event => selectDataset(event.target.value);
window.addEventListener("hashchange", () => {
  const key = new URLSearchParams(location.hash.slice(1)).get("dataset");
  if (key && key !== datasetKey && window.DBGCDatasets[key]) selectDataset(key);
});
const requested = new URLSearchParams(location.hash.slice(1)).get("dataset");
selectDataset(requested && window.DBGCDatasets[requested] ? requested : "main");
