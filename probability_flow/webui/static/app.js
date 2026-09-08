"use strict";
// Front end for the probability-flow network builder. The server owns the graph,
// the inference, and the layout; this file only renders the JSON it returns as SVG,
// plays the layout-animation frames, and posts interactions back.

const SVGNS = "http://www.w3.org/2000/svg";
const R_NODE = 0.8;                 // node radius in data units (matches the server)

let STATE = null;                   // last server state
let POS = {};                       // id -> [x, y] currently displayed
let TRANSFORM = { s: 40, ox: 0, oy: 0 };
let SELECTED = null;

// ---------- API ----------
async function api(path, body) {
  const r = await fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  return r.json();
}
const apiGet = async (p) => (await fetch(p)).json();

// ---------- geometry ----------
function computeTransform(points) {
  const svg = document.getElementById("svg");
  const W = svg.clientWidth, H = svg.clientHeight;
  if (!points.length) return { s: 40, ox: W / 2, oy: H / 2 };
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const pad = R_NODE + 1.3;
  let minx = Math.min(...xs) - pad, maxx = Math.max(...xs) + pad;
  let miny = Math.min(...ys) - pad, maxy = Math.max(...ys) + pad;
  const s = Math.min(W / (maxx - minx || 1), H / (maxy - miny || 1));
  const cx = (minx + maxx) / 2, cy = (miny + maxy) / 2;
  return { s, ox: W / 2 - s * cx, oy: H / 2 + s * cy };  // y up in data, down on screen
}
const toPx = (x, y, t) => [t.ox + t.s * x, t.oy - t.s * y];
const toData = (px, py, t) => [(px - t.ox) / t.s, (t.oy - py) / t.s];

function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// ---------- rendering ----------
function posOf(node, override) {
  const o = override && override[node.id];
  return o ? o : [node.x, node.y];
}

function fillFor(kind) {
  return kind === "premise" ? "#cfe0ff" : kind === "axiom" ? "#ffe6a8" : "#ffffff";
}

function render(state, override, transform, anim) {
  if (!state) return;
  const pts = state.nodes.map(n => posOf(n, override));
  const t = transform || computeTransform(pts);
  TRANSFORM = t;
  const svg = document.getElementById("svg");
  svg.innerHTML = "";
  const byId = {};
  state.nodes.forEach(n => (byId[n.id] = posOf(n, override)));
  const newIds = (anim && anim.newIds) || new Set();
  const alpha = anim ? anim.alpha : 1;

  // edges
  for (const e of state.edges) {
    const a = byId[e.src], b = byId[e.dst];
    if (!a || !b) continue;
    const [ax, ay] = toPx(a[0], a[1], t), [bx, by] = toPx(b[0], b[1], t);
    let dx = bx - ax, dy = by - ay; const L = Math.hypot(dx, dy) || 1;
    dx /= L; dy /= L; const r = R_NODE * t.s;
    const sx = ax + dx * r, sy = ay + dy * r;          // leave the source border
    const ex = bx - dx * (r + 3), ey = by - dy * (r + 3);
    const grown = (newIds.has(e.src) || newIds.has(e.dst)) ? alpha : 1;
    const dash = e.pending ? "5,4" : (e.kind === "undercut" ? "2,3" : "none");
    el("line", { x1: sx, y1: sy, x2: ex, y2: ey, stroke: e.color,
                 "stroke-width": e.pending ? 1.4 : 2, "stroke-dasharray": dash,
                 opacity: grown }, svg);
    // arrowhead
    const h = Math.max(6, r * 0.5), w = h * 0.6;
    const px = -dy, py = dx;
    el("polygon", { points: `${ex},${ey} ${ex - dx*h + px*w},${ey - dy*h + py*w} ${ex - dx*h - px*w},${ey - dy*h - py*w}`,
                    fill: e.color, opacity: grown }, svg);
  }

  // node shapes
  for (const n of state.nodes) {
    const [x, y] = toPx(byId[n.id][0], byId[n.id][1], t);
    const r = R_NODE * t.s;
    const op = newIds.has(n.id) ? alpha : 1;
    const selected = n.id === SELECTED;
    const stroke = n.observed != null ? "#c77d00" : selected ? "#3b4cc0" : "#333";
    const sw = (n.observed != null || selected) ? 3 : 1.2;
    let shape;
    if (n.kind === "conclusion") {
      shape = el("circle", { cx: x, cy: y, r, fill: fillFor(n.kind), stroke,
                             "stroke-width": sw, opacity: op }, svg);
    } else {
      shape = el("rect", { x: x - r, y: y - r, width: 2*r, height: 2*r, rx: r*0.18,
                           fill: fillFor(n.kind), stroke, "stroke-width": sw, opacity: op }, svg);
    }
    shape.setAttribute("data-id", n.id);
    shape.style.cursor = "pointer";
  }

  // labels (on top of every shape)
  for (const n of state.nodes) {
    const [x, y] = toPx(byId[n.id][0], byId[n.id][1], t);
    const r = R_NODE * t.s;
    const op = newIds.has(n.id) ? alpha : 1;
    const font = Math.max(7, Math.min(13, r * 0.34));
    const lines = wrap(n.name, Math.max(5, Math.floor(2.0 * r / (font * 0.55))), 3);
    const belief = n.belief != null ? (n.belief).toFixed(2) : null;
    const total = lines.length + (belief ? 1 : 0);
    const y0 = y - (total - 1) * font * 0.62;
    lines.forEach((ln, i) => {
      const tx = el("text", { x, y: y0 + i * font * 1.18, "font-size": font,
        "text-anchor": "middle", "dominant-baseline": "middle", fill: "#222",
        opacity: op, "pointer-events": "none" }, document.getElementById("svg"));
      tx.textContent = ln;
    });
    if (belief) {
      const tb = el("text", { x, y: y0 + lines.length * font * 1.18, "font-size": font * 0.95,
        "text-anchor": "middle", "dominant-baseline": "middle", fill: "#3b4cc0",
        "font-weight": "600", opacity: op, "pointer-events": "none" },
        document.getElementById("svg"));
      tb.textContent = (n.observed != null ? "obs " : "") + belief;
    }
  }
}

function wrap(text, maxChars, maxLines) {
  const words = text.split(/\s+/); const lines = []; let cur = "";
  for (const w of words) {
    if ((cur + " " + w).trim().length <= maxChars) cur = (cur + " " + w).trim();
    else { if (cur) lines.push(cur); cur = w; }
    if (lines.length >= maxLines) break;
  }
  if (cur && lines.length < maxLines) lines.push(cur);
  if (lines.length === maxLines && (cur || words.length > lines.join(" ").split(/\s+/).length)) {
    let last = lines[maxLines - 1];
    if (last.length > maxChars - 1) last = last.slice(0, maxChars - 1);
    lines[maxLines - 1] = last + "…";
  }
  return lines.length ? lines : [text];
}

// ---------- layout animation ----------
function animate(frames, finalState, newIds) {
  if (!frames || !frames.length) { setState(finalState); return; }
  const allPts = [];
  frames.forEach(f => Object.values(f).forEach(p => allPts.push(p)));
  const t = computeTransform(allPts);
  let i = 0;
  const tick = () => {
    if (i < frames.length) {
      const a = Math.min(1, (i + 1) / Math.max(1, frames.length / 3));
      render(finalState, frames[i], t, { newIds: newIds || new Set(), alpha: a });
      i++;
      setTimeout(tick, 28);
    } else {
      setState(finalState, t);
    }
  };
  tick();
}

function setState(state, transform) {
  STATE = state;
  POS = {};
  state.nodes.forEach(n => (POS[n.id] = [n.x, n.y]));
  document.getElementById("status").textContent =
    `${state.nodes.length} nodes · ${state.edges.length} edges · ` +
    (state.complete ? "complete" : "pending (some lr unset)");
  render(state, null, transform);
  if (SELECTED != null && state.nodes.some(n => n.id === SELECTED)) showDetail(SELECTED);
  else if (SELECTED != null) { SELECTED = null; clearDetail(); }
}

// ---------- detail panel ----------
function clearDetail() {
  document.getElementById("detail").style.display = "none";
  document.getElementById("empty").style.display = "block";
}

async function showDetail(id) {
  SELECTED = id;
  const d = await apiGet(`/api/node/${id}`);
  const node = STATE.nodes.find(n => n.id === id);
  const box = document.getElementById("detail");
  document.getElementById("empty").style.display = "none";
  box.style.display = "block";
  const belief = d.belief != null ? d.belief.toFixed(3) : "—";
  const obs = d.observed;
  box.innerHTML = `
    <div class="kind">${node.kind}${node.is_root ? " · root" : ""}${node.side === "effect" ? " · effect side" : ""}</div>
    <h2 id="nm"></h2>
    <div class="belief">${belief}<small> P(true${obs != null ? " | obs" : ""})</small></div>
    <hr>
    <div class="field"><label>add a linked node</label>
      <div class="row">
        <select id="add-dir" title="which way the new edge points">
          <option value="input">as an input (a cause of this node)</option>
          <option value="effect">as an effect (this node feeds it)</option>
        </select>
      </div>
      <div class="row" style="margin-top:6px">
        <select id="add-kind">
          <option value="support">support (lr&gt;1)</option>
          <option value="rebut">rebut (lr&lt;1)</option>
          <option value="strict">strict</option>
        </select>
      </div>
      <div class="row" style="margin-top:6px">
        <input id="add-name" type="text" placeholder="node name">
      </div>
      <div class="row" style="margin-top:6px">
        <input id="add-lr" type="number" step="0.1" placeholder="lr (optional)">
        <input id="add-prior" type="number" step="0.05" min="0" max="1" value="0.5" title="prior">
      </div>
      <div class="row" style="margin-top:6px"><button class="primary" id="add-go">Add node</button></div>
    </div>
    <hr>
    <div class="field"><label>condition (evidence)</label>
      <div class="row">
        <button id="obs-1"${obs===1?' style="background:#c77d00;color:#fff"':''}>true</button>
        <button id="obs-0"${obs===0?' style="background:#c77d00;color:#fff"':''}>false</button>
        <button id="obs-x"${obs==null?' style="background:#eee"':''}>clear</button>
      </div>
    </div>
    <div class="field"><label>prior P(true)</label>
      <input id="prior" type="number" step="0.05" min="0" max="1" value="${d.prior.toFixed(2)}">
    </div>
    ${d.incoming.length ? `<div class="field"><label>incoming edges · likelihood ratio</label>
      <div id="edges"></div></div>` : ""}
    <div class="field"><label>description</label>
      <textarea id="desc" placeholder="longer description…"></textarea></div>
  `;
  box.querySelector("#nm").textContent = d.name;
  box.querySelector("#desc").value = d.desc || "";
  if (d.incoming.length) {
    const ed = box.querySelector("#edges");
    d.incoming.forEach(e => {
      const row = document.createElement("div"); row.className = "edge-row";
      const nm = document.createElement("span"); nm.className = "nm";
      nm.textContent = `${e.kind}: ${e.src_name}`;
      const inp = document.createElement("input");
      inp.type = "number"; inp.step = "0.1";
      inp.value = e.lr == null ? "" : e.lr; inp.placeholder = "lr";
      inp.onchange = async () => {
        const r = await api("/api/lr", { target_id: id, src_id: e.src,
          lr: inp.value === "" ? null : parseFloat(inp.value) });
        setState(r.state);
      };
      row.appendChild(nm); row.appendChild(inp); ed.appendChild(row);
    });
  }
  box.querySelector("#add-go").onclick = async () => {
    const asEffect = box.querySelector("#add-dir").value === "effect";
    const fields = {
      kind: box.querySelector("#add-kind").value,
      name: box.querySelector("#add-name").value,
      lr: box.querySelector("#add-lr").value, prior: box.querySelector("#add-prior").value || 0.5,
    };
    const r = asEffect
      ? await api("/api/add_effect", { source_id: id, ...fields })
      : await api("/api/add", { target_id: id, ...fields });
    const before = new Set(STATE.nodes.map(n => n.id));
    const newIds = new Set(r.state.nodes.filter(n => !before.has(n.id)).map(n => n.id));
    animate(r.frames, r.state, newIds);
  };
  const obsBtn = (v) => async () => { setState((await api("/api/evidence",
    { node_id: id, value: v })).state); };
  box.querySelector("#obs-1").onclick = obsBtn(1);
  box.querySelector("#obs-0").onclick = obsBtn(0);
  box.querySelector("#obs-x").onclick = obsBtn(null);
  box.querySelector("#prior").onchange = async (ev) =>
    setState((await api("/api/prior", { node_id: id, prior: parseFloat(ev.target.value) })).state);
  box.querySelector("#desc").onblur = async (ev) =>
    setState((await api("/api/desc", { node_id: id, desc: ev.target.value })).state);
}

// ---------- pointer interaction (select + drag) ----------
let drag = null;
function onPointerDown(ev) {
  const id = ev.target.getAttribute && ev.target.getAttribute("data-id");
  if (id == null) { if (ev.target.tagName === "svg") { SELECTED = null; clearDetail(); render(STATE); } return; }
  drag = { id: +id, moved: false, x0: ev.clientX, y0: ev.clientY };
}
function onPointerMove(ev) {
  if (!drag) return;
  if (Math.hypot(ev.clientX - drag.x0, ev.clientY - drag.y0) > 3) drag.moved = true;
  if (!drag.moved) return;
  const svg = document.getElementById("svg"); const rect = svg.getBoundingClientRect();
  POS[drag.id] = toData(ev.clientX - rect.left, ev.clientY - rect.top, TRANSFORM);
  render(STATE, POS, TRANSFORM);
}
async function onPointerUp() {
  if (!drag) return;
  const d = drag; drag = null;
  if (!d.moved) { showDetail(d.id); render(STATE, POS, TRANSFORM); return; }
  await api("/api/move", { node_id: d.id, x: POS[d.id][0], y: POS[d.id][1] });
}

// ---------- toolbar ----------
function initToolbar() {
  document.getElementById("btn-new").onclick = async () => {
    const name = prompt("Name the root claim:", "Claim");
    if (name === null) return;
    SELECTED = null; clearDetail();
    setState((await api("/api/reset", { root_name: name })).state);
  };
  document.getElementById("btn-load").onclick = () => document.getElementById("file").click();
  document.getElementById("file").onchange = async (ev) => {
    const f = ev.target.files[0]; if (!f) return;
    const text = await f.text();
    try {
      const r = await api("/api/load", { json: text });
      SELECTED = null; clearDetail();
      animate(r.frames, r.state, new Set(r.state.nodes.map(n => n.id)));
    } catch (e) { alert("Could not load: " + e.message); }
    ev.target.value = "";
  };
}

// ---------- boot ----------
window.addEventListener("load", async () => {
  initToolbar();
  const svg = document.getElementById("svg");
  svg.addEventListener("pointerdown", onPointerDown);
  window.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("resize", () => render(STATE));
  setState(await apiGet("/api/state"));
});
