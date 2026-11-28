"""bench/summary.json -> bench/speed.html (the comparison page). Run tools/speed_report.py first."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
summary = json.loads((HERE / "bench" / "summary.json").read_text(encoding="utf-8"))

PAGE = r"""<title>Rust エンジンの速度</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&family=Zen+Kaku+Gothic+New:wght@700&display=swap">
<style>
/* Layout: one reading column; summary tiles, then the overall chart, then the per-stage chart, then the full table. */
:root {
  --bg: #f5f6f8; --surface: #fdfdfe; --ink: #0f1720; --ink-2: #4a5361; --muted: #7d8591;
  --grid: #e3e6ea; --axis: #c5cad2; --ring: rgba(15,23,32,0.10);
  --py: #9aa1ab; --rs: #2a78d6; --good: #006300;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #b9bec6;
  --font-body: "Noto Sans JP", system-ui, "Segoe UI", "Yu Gothic UI", Meiryo, sans-serif;
  --font-head: "Zen Kaku Gothic New", "Noto Sans JP", system-ui, "Yu Gothic UI", sans-serif;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0f1114; --surface: #181a1e; --ink: #eef1f5; --ink-2: #c2c8d0; --muted: #8e959f;
  --grid: #2a2e34; --axis: #3a3f46; --ring: rgba(255,255,255,0.10);
  --py: #6f7680; --rs: #3987e5; --good: #0ca30c;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #555b63;
  color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #0f1114; --surface: #181a1e; --ink: #eef1f5; --ink-2: #c2c8d0; --muted: #8e959f;
  --grid: #2a2e34; --axis: #3a3f46; --ring: rgba(255,255,255,0.10);
  --py: #6f7680; --rs: #3987e5; --good: #0ca30c;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #555b63;
  color-scheme: dark; }
body { background: var(--bg); color: var(--ink); font-family: var(--font-body); line-height: 1.7; }
.wrap { max-width: 960px; margin: 0 auto; padding-block: 40px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 40px; }
h1, h2 { font-family: var(--font-head); text-wrap: balance; margin: 0; line-height: 1.35; }
h1 { font-size: 1.9rem; }
h2 { font-size: 1.3rem; }
p { margin: 0; max-width: 68ch; }
.lead { color: var(--ink-2); }
.meta { display: flex; flex-wrap: wrap; gap: 6px 10px; margin-top: 12px; }
.chip { font-size: 0.78rem; color: var(--ink-2); border: 1px solid var(--ring); border-radius: 999px; padding: 2px 10px; background: var(--surface); }
header { display: grid; gap: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 14px 16px; display: grid; gap: 4px; min-width: 0; }
.tile .label { font-size: 0.8rem; color: var(--ink-2); }
.tile .value { font-size: 1.7rem; font-weight: 700; line-height: 1.2; }
.tile .value small { font-size: 0.9rem; font-weight: 500; color: var(--ink-2); margin-left: 2px; }
.tile .from { font-size: 0.82rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.tile .delta { font-size: 0.82rem; color: var(--good); font-weight: 500; }
section { display: grid; gap: 14px; min-width: 0; }
.panel { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 16px; min-width: 0; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 0.82rem; color: var(--ink-2); margin-bottom: 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.chart { width: 100%; position: relative; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart text { font-family: var(--font-body); }
.tip { position: absolute; pointer-events: none; background: var(--ink); color: var(--bg); font-size: 0.78rem; line-height: 1.5;
  padding: 6px 9px; border-radius: 6px; white-space: nowrap; transform: translate(-50%, calc(-100% - 10px)); z-index: 5; }
.note { font-size: 0.85rem; color: var(--ink-2); }
.tablewrap { overflow-x: auto; background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; }
table { border-collapse: collapse; width: 100%; font-size: 0.82rem; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 10px; text-align: right; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--ink-2); font-weight: 500; background: var(--surface); }
tbody tr:last-child td { border-bottom: none; }
td.faster { color: var(--good); font-weight: 500; }
ul.notes { margin: 0; padding-left: 1.2em; display: grid; gap: 6px; font-size: 0.88rem; color: var(--ink-2); max-width: 72ch; }
@media (max-width: 520px) { h1 { font-size: 1.5rem; } .tile .value { font-size: 1.45rem; } }
</style>

<div class="wrap">
  <header>
    <h1>Rust エンジンの速度</h1>
    <p class="lead">kataribe のエディタが使う HTTP の口に、Python のエンジン（今の editor_engine）と Rust のエンジンへ同じ問い合わせを同じ順に送り、全体の時間と、各エンジンが自分で記録した段階ごとの時間を比べました。</p>
    <div class="meta" id="meta"></div>
  </header>

  <div class="tiles" id="tiles"></div>

  <section>
    <h2>全体：1回の合成にかかる時間</h2>
    <p class="note" id="overall-note"></p>
    <div class="panel">
      <div class="legend"><span><i style="background:var(--py)"></i>Python</span><span><i style="background:var(--rs)"></i>Rust</span></div>
      <div class="chart" id="overall"></div>
    </div>
  </section>

  <section>
    <h2>細かいところ：段階ごとの内訳</h2>
    <p class="note">各条件の平均（ms）。上の棒が Python、下の棒が Rust。棒にカーソルを当てると値が出ます。</p>
    <div class="panel">
      <div class="legend" id="stage-legend"></div>
      <div class="chart" id="stages"></div>
    </div>
    <p class="note" id="stage-note"></p>
  </section>

  <section>
    <h2>起動とストリーミング</h2>
    <div class="panel"><div class="legend"><span><i style="background:var(--py)"></i>Python</span><span><i style="background:var(--rs)"></i>Rust</span></div><div class="chart" id="startup"></div></div>
  </section>

  <section>
    <h2>全部の数字</h2>
    <div class="tablewrap"><table id="table"></table></div>
    <div class="tablewrap"><table id="rust-table"></table></div>
  </section>

  <section>
    <h2>測り方</h2>
    <ul class="notes" id="notes"></ul>
  </section>
</div>

<script>
const DATA = __DATA__;
const COND = {
  short: "短文", medium: "中文", long: "長文", no_speaker: "中文・話者なし", reply: "短い返事（長さの測り直し）",
  chain: "続き生成（前の行につなぐ）", caption: "キャプションあり", reference: "参照音声あり",
  stream_m: "ストリーミング・中文", stream_l: "ストリーミング・長文"
};
const STAGES = [
  ["cond", "条件づけ・長さ予測", "--s1"], ["audio_in", "参照・前の行の音声", "--s2"], ["sampling", "サンプリング（K/V・adaLN・DiT 16回）", "--s3"],
  ["trim", "末尾処理（先読みの切り・無音）", "--s4"], ["decode", "デコード（codec）", "--s5"], ["watermark", "透かし", "--s6"], ["other", "その他（HTTP・テキスト処理・WAV など）", "--s7"]
];
const order = Object.keys(COND).filter(k => DATA.py.conds[k] && DATA.rs.conds[k]);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d = 0) => v.toLocaleString("ja-JP", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (a, b) => { const v = Math.round((b - a) / a * 100); return `${v < 0 ? "−" : "+"}${Math.abs(v)}`; };
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
function niceMax(v) {
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function ticks(max) {
  const p = Math.pow(10, Math.floor(Math.log10(max)));
  let step = p;
  for (const s of [p / 5, p / 4, p / 2, p, 2 * p]) if (max / s <= 6) { step = s; break; }
  const out = [];
  for (let t = 0; t <= max + 1e-9; t += step) out.push(t);
  return out;
}
// round data-end, square at the baseline
function barPath(x, y, w, h, r) {
  r = Math.min(r, w, h / 2);
  if (w <= 0) return "";
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
}
// tooltip
function attachTip(container) {
  const tip = document.createElement("div");
  tip.className = "tip"; tip.hidden = true; container.appendChild(tip);
  container.addEventListener("pointermove", e => {
    const t = e.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    const box = container.getBoundingClientRect();
    tip.innerHTML = t.getAttribute("data-tip");
    tip.style.left = Math.min(Math.max(e.clientX - box.left, 80), box.width - 80) + "px";
    tip.style.top = (e.clientY - box.top) + "px";
    tip.hidden = false;
  });
  container.addEventListener("pointerleave", () => { tip.hidden = true; });
}

function header() {
  const m = DATA.meta;
  document.getElementById("meta").innerHTML = m.chips.map(c => `<span class="chip">${c}</span>`).join("");
  const p = DATA.py, r = DATA.rs, c = k => [p.conds[k], r.conds[k]];
  const tiles = [
    ["起動して最初の音声が返るまで", p.start_to_first_audio_s, r.start_to_first_audio_s, "秒", 1],
    [`中文 1行（音声 ${fmt(c("medium")[0].audio_median, 1)} 秒）`, c("medium")[0].wall_median, c("medium")[1].wall_median, "ms", 0],
    [`長文 1行（音声 ${fmt(c("long")[0].audio_median, 1)} 秒）`, c("long")[0].wall_median, c("long")[1].wall_median, "ms", 0],
    ["続き生成 1行", c("chain")[0].wall_median, c("chain")[1].wall_median, "ms", 0],
  ];
  document.getElementById("tiles").innerHTML = tiles.map(([label, a, b, unit, d]) => `
    <div class="tile"><div class="label">${label}</div>
      <div class="value">${fmt(b, d)}<small>${unit}</small></div>
      <div class="from">Python ${fmt(a, d)} ${unit} → Rust</div>
      <div class="delta">${b < a ? "−" : "+"}${fmt(Math.abs(a - b), d)} ${unit}（${pct(a, b)}%）</div></div>`).join("");
}

function overall() {
  const box = document.getElementById("overall");
  box.innerHTML = "";
  const W = Math.max(box.clientWidth, 320), narrow = W < 560;
  const labelW = narrow ? 0 : 200, rowH = narrow ? 64 : 44, top = 8, axisH = 26, right = narrow ? 70 : 130;
  const H = top + order.length * rowH + axisH;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "条件ごとの合成時間の中央値" }, box);
  const max = niceMax(Math.max(...order.map(k => Math.max(DATA.py.conds[k].wall_median, DATA.rs.conds[k].wall_median))));
  const x0 = labelW, x1 = W - right, sx = v => x0 + (x1 - x0) * v / max;
  const tk = ticks(max);
  tk.forEach((t, ti) => {
    el("line", { x1: sx(t), x2: sx(t), y1: top, y2: H - axisH, stroke: css("--grid"), "stroke-width": 1 }, svg);
    el("text", { x: sx(t), y: H - 8, "text-anchor": "middle", "font-size": 11, fill: css("--muted") }, svg, ti === tk.length - 1 ? `${fmt(t)} ms` : fmt(t));
  });
  order.forEach((k, i) => {
    const y = top + i * rowH, a = DATA.py.conds[k], b = DATA.rs.conds[k];
    const barTop = narrow ? y + 24 : y + 8;
    el("text", { x: narrow ? 0 : 0, y: narrow ? y + 16 : y + 23, "font-size": 12.5, fill: css("--ink") }, svg, COND[k]);
    if (!narrow) el("text", { x: 0, y: y + 38, "font-size": 11, fill: css("--muted") }, svg, `音声 ${fmt(a.audio_median, 2)} 秒`);
    [[a, "--py", "Python"], [b, "--rs", "Rust"]].forEach(([c, color, name], j) => {
      const yy = barTop + j * 14;
      const p = el("path", { d: barPath(x0, yy, sx(c.wall_median) - x0, 12, 4), fill: css(color),
        "data-tip": `${COND[k]}・${name}<br>中央値 ${fmt(c.wall_median, 1)} ms ／ 平均 ${fmt(c.wall_mean, 1)} ms<br>${c.n} 回、音声 ${fmt(c.audio_median, 2)} 秒` }, svg);
      el("text", { x: sx(c.wall_median) + 6, y: yy + 10, "font-size": 11, fill: css("--ink-2") }, svg, fmt(c.wall_median));
    });
    el("text", { x: W, y: barTop + 20, "text-anchor": "end", "font-size": 12, "font-weight": 500,
      fill: b.wall_median < a.wall_median ? css("--good") : css("--ink-2") }, svg,
      `${b.wall_median < a.wall_median ? "−" : "+"}${fmt(Math.abs(a.wall_median - b.wall_median))} ms（${pct(a.wall_median, b.wall_median)}%）`);
  });
  el("line", { x1: x0, x2: x0, y1: top, y2: H - axisH, stroke: css("--axis"), "stroke-width": 1 }, svg);
  attachTip(box);
}

function stages() {
  document.getElementById("stage-legend").innerHTML = STAGES.map(([, label, c]) => `<span><i style="background:var(${c})"></i>${label}</span>`).join("");
  const box = document.getElementById("stages");
  box.innerHTML = "";
  const W = Math.max(box.clientWidth, 320);
  const labelW = 56, rowH = 64, top = 6, axisH = 26, right = 56, barH = 14;
  const H = top + order.length * rowH + axisH;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "段階ごとの時間の内訳" }, box);
  const total = c => STAGES.reduce((s, [key]) => s + c.stages_mean[key], 0);
  const max = niceMax(Math.max(...order.map(k => Math.max(total(DATA.py.conds[k]), total(DATA.rs.conds[k])))));
  const x0 = labelW, x1 = W - right, sx = v => (x1 - x0) * v / max;
  const tk = ticks(max);
  tk.forEach((t, ti) => {
    el("line", { x1: x0 + sx(t), x2: x0 + sx(t), y1: top, y2: H - axisH, stroke: css("--grid"), "stroke-width": 1 }, svg);
    el("text", { x: x0 + sx(t), y: H - 8, "text-anchor": "middle", "font-size": 11, fill: css("--muted") }, svg, ti === tk.length - 1 ? `${fmt(t)} ms` : fmt(t));
  });
  order.forEach((k, i) => {
    const y = top + i * rowH;
    el("text", { x: 0, y: y + 13, "font-size": 12.5, fill: css("--ink") }, svg, COND[k]);
    [["py", "Python"], ["rs", "Rust"]].forEach(([eng, name], j) => {
      const c = DATA[eng].conds[k];
      const yy = y + 20 + j * (barH + 4);
      el("text", { x: x0 - 8, y: yy + 11, "text-anchor": "end", "font-size": 10.5, fill: css("--muted") }, svg, name);
      let x = x0;
      const segs = STAGES.filter(([key]) => c.stages_mean[key] > 0.05);
      segs.forEach(([key, label, color], si) => {
        const w = sx(c.stages_mean[key]);
        const last = si === segs.length - 1;
        const gap = last ? 0 : Math.min(2, w / 3);
        const d = last ? barPath(x, yy, w, barH, 4) : `M${x},${yy}h${Math.max(w - gap, 0.5)}v${barH}h${-Math.max(w - gap, 0.5)}Z`;
        el("path", { d, fill: css(color), "data-tip": `${COND[k]}・${name}<br>${label}: ${fmt(c.stages_mean[key], 1)} ms` }, svg);
        x += w;
      });
      el("text", { x: x + 6, y: yy + 11, "font-size": 11, fill: css("--ink-2") }, svg, fmt(total(c)));
    });
  });
  el("line", { x1: x0, x2: x0, y1: top, y2: H - axisH, stroke: css("--axis"), "stroke-width": 1 }, svg);
  attachTip(box);
}

function startup() {
  const box = document.getElementById("startup");
  box.innerHTML = "";
  const rows = [
    ["起動して受け付け開始まで", DATA.py.ready_s * 1000, DATA.rs.ready_s * 1000],
    ["最初の合成（読み込み込み）", DATA.py.first_synthesis_s * 1000, DATA.rs.first_synthesis_s * 1000],
  ];
  for (const k of ["stream_m", "stream_l"]) {
    const a = DATA.py.conds[k], b = DATA.rs.conds[k];
    if (a && b && a.first_audio_median != null) rows.push([`${COND[k]}：最初の音が届くまで`, a.first_audio_median, b.first_audio_median]);
  }
  const W = Math.max(box.clientWidth, 320), narrow = W < 560, labelW = narrow ? 0 : 220, rowH = narrow ? 58 : 40, right = 130;
  const H = rows.length * rowH + 4;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "起動とストリーミングの時間" }, box);
  // each row on its own scale (seconds vs ms differ by 100x); the value labels carry the numbers
  rows.forEach(([label, a, b], i) => {
    const y = i * rowH, max = Math.max(a, b), x0 = labelW, x1 = W - right;
    el("text", { x: 0, y: narrow ? y + 13 : y + 20, "font-size": 12.5, fill: css("--ink") }, svg, label);
    const unit = v => v >= 1000 ? `${fmt(v / 1000, 1)} 秒` : `${fmt(v)} ms`;
    [[a, "--py", "Python"], [b, "--rs", "Rust"]].forEach(([v, color, name], j) => {
      const yy = (narrow ? y + 20 : y + 6) + j * 14;
      el("path", { d: barPath(x0, yy, (x1 - x0) * v / max, 12, 4), fill: css(color), "data-tip": `${label}・${name}: ${unit(v)}` }, svg);
      el("text", { x: x0 + (x1 - x0) * v / max + 6, y: yy + 10, "font-size": 11, fill: css("--ink-2") }, svg, unit(v));
    });
  });
  attachTip(box);
}

function tables() {
  const head = `<thead><tr><th>条件</th><th>回数</th><th>音声（秒）</th><th>Python 中央値</th><th>Rust 中央値</th><th>差</th><th>Python 平均</th><th>Rust 平均</th><th>パス数 Py/Rs</th>
    ${STAGES.map(([, l]) => `<th>${l.replace(/（.*）/, "")} Py</th><th>Rs</th>`).join("")}</tr></thead>`;
  const body = order.map(k => {
    const a = DATA.py.conds[k], b = DATA.rs.conds[k];
    return `<tr><td>${COND[k]}</td><td>${a.n}</td><td>${fmt(a.audio_median, 2)}</td><td>${fmt(a.wall_median, 1)}</td><td>${fmt(b.wall_median, 1)}</td>
      <td class="${b.wall_median < a.wall_median ? "faster" : ""}">${fmt(b.wall_median - a.wall_median, 1)}</td><td>${fmt(a.wall_mean, 1)}</td><td>${fmt(b.wall_mean, 1)}</td>
      <td>${fmt(a.passes_mean, 2)} / ${fmt(b.passes_mean, 2)}</td>
      ${STAGES.map(([key]) => `<td>${fmt(a.stages_mean[key], 1)}</td><td>${fmt(b.stages_mean[key], 1)}</td>`).join("")}</tr>`;
  }).join("");
  document.getElementById("table").innerHTML = head + `<tbody>${body}</tbody>`;
  const RK = [["prepare", "受け取り〜トークン化"], ["text", "テキストエンコーダ"], ["dur", "時間予測ほか"], ["kv", "文脈 K/V"], ["adaln", "adaLN 表"],
              ["plan", "DiT plan"], ["loop", "DiT ループの残り"], ["trim", "末尾処理"], ["decode", "デコード"], ["watermark", "透かし"], ["wav", "WAV 化"], ["wait", "待ち"]];
  const rhead = `<thead><tr><th>Rust の内側（平均 ms）</th>${RK.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead>`;
  const rbody = order.map(k => {
    const r = DATA.rs.conds[k].raw_mean, v = { ...r, loop: (r.sample || 0) - (r.plan || 0) };
    return `<tr><td>${COND[k]}</td>${RK.map(([key]) => `<td>${fmt(v[key] || 0, 1)}</td>`).join("")}</tr>`;
  }).join("");
  document.getElementById("rust-table").innerHTML = rhead + `<tbody>${rbody}</tbody>`;
}

function notes() {
  document.getElementById("overall-note").textContent = DATA.meta.overall_note;
  document.getElementById("stage-note").textContent = DATA.meta.stage_note;
  document.getElementById("notes").innerHTML = DATA.meta.notes.map(n => `<li>${n}</li>`).join("");
}

function draw() { overall(); stages(); startup(); }
header(); tables(); notes(); draw();
let raf = 0;
window.addEventListener("resize", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); });
for (const q of ["(prefers-color-scheme: dark)"]) matchMedia(q).addEventListener("change", draw);
new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
</script>
"""

meta = json.loads((HERE / "bench" / "meta.json").read_text(encoding="utf-8"))
data = {"py": summary["py"], "rs": summary["rs"], "meta": meta}
out = HERE / "bench" / "speed.html"
out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
print("wrote", out)
