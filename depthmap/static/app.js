"use strict";
const $ = id => document.getElementById(id), NSIDE = 128, RAD = Math.PI / 180, S2 = Math.SQRT2;
const map = $("map"), lines = $("lines"), view = {ra: 0, y: 0, zoom: 1}, state = {layer: null, outline: null, pinned: null, hovered: null, place: null, reports: [], surveys: null};
const DEPTH = [18, 25], HIGHLIGHT = [231, 102, 36], el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };

// ---- colour
let ramp, noneColour, theme;
function readTheme() {
  const s = getComputedStyle(document.documentElement), v = n => s.getPropertyValue(n).trim();
  const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), stops = v("--ramp").split(",").map(rgb);
  ramp = t => { const x = Math.max(0, Math.min(1, t)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)); return stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * (x - i))); };
  noneColour = rgb(v("--none"));
  theme = {grid: v("--grid"), ecliptic: v("--ecliptic"), galaxy: v("--galaxy"), ink: v("--ink"), ink2: v("--ink2"), mark: v("--mark"), ring: v("--mark-ring"), page: rgb(v("--page"))};
  $("ramp").style.background = `linear-gradient(90deg,${v("--ramp")})`;
}
const pack = (c, a = 255) => (a << 24 | c[2] << 16 | c[1] << 8 | c[0]) >>> 0;

// ---- Mollweide, east to the left. x in [-2, 2], y in [-1, 1] for the whole sky
const thetaOf = (() => { // auxiliary angle against declination, from a table
  const t = new Float64Array(1801);
  for (let i = 0; i <= 1800; i++) {
    const d = (i / 10 - 90) * RAD; let a = d;
    if (Math.abs(d) > 89.9 * RAD) a = Math.sign(d) * Math.PI / 2; else for (let k = 0; k < 30; k++) a -= (2 * a + Math.sin(2 * a) - Math.PI * Math.sin(d)) / (2 + 2 * Math.cos(2 * a));
    t[i] = a;
  }
  return d => { const x = (d + 90) * 10, i = Math.max(0, Math.min(1799, Math.floor(x))); return t[i] + (t[i + 1] - t[i]) * (x - i); };
})();
const wrap = d => ((d + 180) % 360 + 360) % 360 - 180;
function size() { const r = map.getBoundingClientRect(); return {w: r.width, h: r.height, k: Math.min(r.width / 4.15, r.height / 2.15) * view.zoom}; }
function toScreen(ra, dec) { const {w, h, k} = size(), t = thetaOf(dec); return [w / 2 - k * wrap(ra - view.ra) / 90 * Math.cos(t), h / 2 - k * (Math.sin(t) - view.y)]; }
function toSky(x, y) {
  const {w, h, k} = size(), s = (h / 2 - y) / k + view.y;
  if (Math.abs(s) >= 1) return null;
  const t = Math.asin(s), l = -(x - w / 2) / k * 90 / Math.cos(t);
  if (Math.abs(l) > 180) return null;
  return [((view.ra + l) % 360 + 360) % 360, Math.asin((2 * t + Math.sin(2 * t)) / Math.PI) / RAD];
}
function pixelOf(ra, z) { // HEALPix ring number, z = sin(dec)
  const tt = (((ra / 90) % 4) + 4) % 4, za = Math.abs(z), n = NSIDE;
  if (za <= 2 / 3) {
    const up = Math.floor(n * (.5 + tt - z * .75)), down = Math.floor(n * (.5 + tt + z * .75)), ring = n + 1 + up - down, shift = 1 - (ring & 1);
    return 2 * n * (n - 1) + (ring - 1) * 4 * n + ((up + down - n + shift + 1) >> 1) % (4 * n);
  }
  const part = tt - Math.floor(tt), s = n * Math.sqrt(3 * (1 - za)), ring = Math.floor(part * s) + Math.floor((1 - part) * s) + 1, column = Math.floor(tt * ring) % (4 * ring);
  return z > 0 ? 2 * ring * (ring - 1) + column : 12 * n * n - 2 * ring * (ring + 1) + column;
}
function centreOf(p) { // RA and Dec of a HEALPix ring pixel
  const n = NSIDE, cap = 2 * n * (n - 1), last = 12 * n * n, polar = (q, i) => (q - 2 * i * (i - 1) + .5) * 90 / i;
  let ra, z;
  if (p < cap) { const i = Math.floor((1 + Math.sqrt(1 + 2 * p)) / 2); ra = polar(p, i); z = 1 - i * i / (3 * n * n); }
  else if (p < last - cap) { const q = p - cap, i = Math.floor(q / (4 * n)) + n; ra = (q % (4 * n) + ((i + n) & 1 ? 0 : .5)) * 90 / n; z = (2 * n - i) * 2 / (3 * n); }
  else { const q = last - 1 - p, i = Math.floor((1 + Math.sqrt(1 + 2 * q)) / 2); ra = 360 - polar(q, i); z = i * i / (3 * n * n) - 1; }
  return [ra, Math.asin(z) / RAD];
}

// ---- drawing
let pending = false;
const draw = () => { $("out").disabled = view.zoom <= 1; if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; paint(); overlay(); }); } };
function outline(out, inside, W, H, thick) { // the colours inside the line stay as in the legend
  const line = pack(HIGHLIGHT), open = (x, y) => x >= 0 && x < W && y >= 0 && y < H && !inside[y * W + x];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
    if (inside[y * W + x] && (open(x - thick, y) || open(x + thick, y) || open(x, y - thick) || open(x, y + thick))) out[y * W + x] = line;
}
function paint() {
  const {w, h, k} = size(), dpr = Math.min(2, devicePixelRatio || 1), W = Math.round(w * dpr), H = Math.round(h * dpr);
  if (map.width !== W || map.height !== H) { map.width = W; map.height = H; }
  const g = map.getContext("2d"), img = g.createImageData(W, H), out = new Uint32Array(img.data.buffer), data = state.layer, mark = state.outline?.pixels, inside = mark && new Uint8Array(W * H), K = k * dpr;
  const lut = new Uint32Array(256), found = state.found;
  for (let b = 0; b < 256; b++) lut[b] = b === 0 ? pack(noneColour) : pack(ramp(found ? b / 100 : (17 + (b - 1) / 20 - DEPTH[0]) / (DEPTH[1] - DEPTH[0])));
  const dim = lut.map(c => pack([c & 255, c >> 8 & 255, c >> 16 & 255].map((x, i) => Math.round(x * .45 + theme.page[i] * .55))));   // outside the highlighted search
  if (data) for (let j = 0; j < H; j++) {
    const s = (H / 2 - j - .5) / K + view.y;
    if (Math.abs(s) >= 1) continue;
    const t = Math.asin(s), z = (2 * t + Math.sin(2 * t)) / Math.PI, step = 90 / (K * Math.cos(t)), reach = 180 / step;
    const from = Math.max(0, Math.ceil(W / 2 - reach - .5)), to = Math.min(W - 1, Math.floor(W / 2 + reach - .5));
    for (let i = from; i <= to; i++) { const p = pixelOf(view.ra - (i + .5 - W / 2) * step, z); out[j * W + i] = mark && !mark[p] ? dim[data[p]] : lut[data[p]]; if (mark && mark[p]) inside[j * W + i] = 1; }
  }
  if (mark && data) outline(out, inside, W, H, Math.round(2 * dpr));
  g.putImageData(img, 0, 0);
}
function overlay() {
  const {w, h, k} = size(), dpr = Math.min(2, devicePixelRatio || 1), g = lines.getContext("2d");
  lines.width = Math.round(w * dpr); lines.height = Math.round(h * dpr); g.scale(dpr, dpr);
  const path = points => { g.beginPath(); let last = null; for (const [ra, dec] of points) { const l = wrap(ra - view.ra), p = toScreen(ra, dec); if (last == null || Math.abs(l - last) > 90) g.moveTo(...p); else g.lineTo(...p); last = l; } g.stroke(); };
  const span = (a, b, n, f) => Array.from({length: n + 1}, (_, i) => f(a + (b - a) * i / n)), gap = view.zoom > 9 ? 5 : view.zoom > 3.5 ? 10 : 30;
  g.lineWidth = 1; g.strokeStyle = theme.grid;
  for (let ra = 0; ra < 360; ra += gap) path(span(-90, 90, 90, d => [ra, d]));
  for (let d = -90 + gap; d < 90; d += gap) path(span(-179.99, 179.99, 180, l => [view.ra + l, d]));
  path(span(-90, 90, 90, d => [view.ra + 179.999, d])); path(span(-90, 90, 90, d => [view.ra - 179.999, d]));
  const circle = (pr, pd, n0) => span(0, 360, 360, a => { // great circle around a pole
    const [p, q] = [pr * RAD, pd * RAD], P = [Math.cos(q) * Math.cos(p), Math.cos(q) * Math.sin(p), Math.sin(q)], A = [-Math.sin(p), Math.cos(p), 0], B = [P[1] * A[2] - P[2] * A[1], P[2] * A[0] - P[0] * A[2], P[0] * A[1] - P[1] * A[0]];
    const c = Math.cos(a * RAD), s = Math.sin(a * RAD), v = A.map((x, i) => x * c + B[i] * s); return [Math.atan2(v[1], v[0]) / RAD, Math.asin(v[2]) / RAD]; });
  g.lineWidth = 1.5; g.strokeStyle = theme.ecliptic; path(circle(270, 66.5607)); g.strokeStyle = theme.galaxy; g.setLineDash([6, 5]); path(circle(192.8595, 27.1283)); g.setLineDash([]);
  g.lineJoin = "round"; g.font = "11px system-ui,sans-serif"; g.lineWidth = 3; g.strokeStyle = `rgb(${theme.page})`; g.textAlign = "center"; g.textBaseline = "middle";
  const label = (text, x, y, c) => { if (x > 16 && x < w - 16 && y > 52 - map.offsetTop && y < h - 8) { g.strokeText(text, x, y); g.fillStyle = c; g.fillText(text, x, y); } };
  const base = Math.max(-85, Math.min(85, Math.round((toSky(w / 2, h / 2) || [0, 0])[1] / gap) * gap));
  const step = gap * Math.ceil(44 / (k * gap / 90));   // labels at least 44 px apart
  for (let ra = 0; ra < 360; ra += step) if (Math.abs(wrap(ra - view.ra)) < 171) label(ra + "°", ...toScreen(ra, base), theme.ink2);
  for (let d = -90 + step; d < 90; d += step) if (d !== base) label((d > 0 ? "+" : "") + d + "°", ...toScreen(view.ra, d), theme.ink2);
  for (const [name, pr, pd, at, c] of [["Ecliptic", 270, 66.5607, 120, theme.ecliptic], ["Milky Way", 192.8595, 27.1283, 60, theme.galaxy]]) {
    const spots = circle(pr, pd).map(p => toScreen(...p)).filter(p => p[0] > 60 && p[0] < w - 60 && p[1] > 70 - map.offsetTop && p[1] < h - 30);
    if (spots.length) { const p = spots[Math.floor(spots.length * at / 360)]; label(name, p[0], p[1] - 9, c); }
  }
  if (state.outline?.spots && k / 200 < 5) for (const [r, c] of [[4.5, theme.mark], [3, `rgb(${HIGHLIGHT})`]]) { // a map cell is k / 200 px: mark small fields until their real shape shows
    g.fillStyle = c; g.beginPath();
    for (const s of state.outline.spots) { const [x, y] = toScreen(...s); g.moveTo(x + r, y); g.arc(x, y, r, 0, 7); }
    g.fill();
  }
  for (const r of state.reports) if (r.status === "planned" && r.centre) { const p = toScreen(...r.centre); g.lineWidth = 2; g.strokeStyle = theme.ecliptic; g.beginPath(); g.arc(...p, 7, 0, 7); g.stroke(); }
  if (state.place) { const p = toScreen(state.place.ra, state.place.dec); for (const [lw, c] of [[5, theme.ring], [2, theme.mark]]) { g.lineWidth = lw; g.strokeStyle = c; g.beginPath(); g.arc(...p, 8, 0, 7); g.stroke(); } }
}

// ---- data
const mode = () => document.querySelector("[name=view]:checked").value, au = () => +$("au").value, unverified = () => $("unverified").checked, motion = () => $("motion").checked;
async function api(path, options) {
  let r;
  try { r = await fetch(path, options); } catch { throw new Error("The server did not answer. Check your connection and try again."); }
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `The server answered ${r.status}.`);
  return r;
}
const post = (path, body, key, method = "POST") => api(path, {method, headers: {"Content-Type": "application/json", ...(key && {Authorization: "Bearer " + key})}, body: body && JSON.stringify(body)}).then(r => r.json());
function say(text) { $("status").textContent = text || ""; $("status").hidden = !text; }
let turn = 0, slow;
async function loadMap() {
  const mine = ++turn, found = mode() === "found", q = new URLSearchParams({layer: found ? "found" : "depth95", au: au(), mag: $("mag").value, unverified: unverified(), motion: motion()});
  legend(); map.classList.add("loading"); $("hover").hidden = true;
  clearTimeout(slow); slow = setTimeout(() => say("Loading the map…"), 300);
  try { const b = new Uint8Array(await (await api("/api/v1/map?" + q)).arrayBuffer()); if (mine !== turn) return; state.layer = b; state.found = found; say(""); }
  catch (e) { if (mine !== turn) return; state.layer = null; say(e.message); }   // no map is better than one that contradicts the controls
  clearTimeout(slow); map.classList.remove("loading"); draw();
}
function legend() {
  const found = mode() === "found";
  $("legendTitle").textContent = found ? `Share of r = ${(+$("mag").value).toFixed(1)} objects already found` : "Faintest r reached, 95% of best";
  $("ticks").replaceChildren(...(found ? ["0%", "25%", "50%", "75%", "100%"] : ["18", "19", "20", "21", "22", "23", "24", "25+"]).map(t => el("span", t)));
  $("none").lastChild.textContent = found ? "None found yet" : "No depth estimate at this distance";
}

// ---- highlight: the search under the pointer, otherwise the one kept on with a click or tap
const areas = new Map(); let rest;
async function area(id) {
  if (!areas.has(id)) {
    const pixels = new Uint8Array(await (await api(`/api/v1/searches/${id}/pixels`)).arrayBuffer()), at = [];
    pixels.forEach((v, p) => { if (v) at.push(p); });
    areas.set(id, {pixels, spots: at.length < 1500 ? at.map(centreOf) : null});
  }
  return areas.get(id);
}
async function highlight() {
  const id = state.hovered || state.pinned;
  try { const a = id && await area(id); if (id === (state.hovered || state.pinned)) { state.outline = a; draw(); } } catch (e) { say(e.message); }
}
function hoverSearch(id) {
  clearTimeout(rest); state.hovered = id;
  if (!id || areas.has(id)) highlight(); else rest = setTimeout(highlight, 80);   // no request for rows the pointer only passes over
}
const touch = matchMedia("(hover:none)");
function setPinned(id, name) {
  state.pinned = id; if (!id || touch.matches) state.hovered = null;
  $("shown").hidden = !id; $("shownName").textContent = name || "";
  document.querySelectorAll(".on-map").forEach(r => r.mark()); highlight();
}
function pin(id, row) {
  const top = row.getBoundingClientRect().top;
  setPinned(state.pinned === id ? null : id, row.querySelector("h4 button").textContent);
  const shift = row.getBoundingClientRect().top - top;   // details closing above must not move the row away from the finger
  row.closest("[role=tabpanel]").scrollTop += shift; scrollBy(0, row.getBoundingClientRect().top - top);
}
function highlightable(row, id, folds = false) { // `folds`: the details show only while the row is on
  row.classList.add("on-map");
  const name = row.querySelector("h4").firstChild, b = el("button", name.textContent); name.replaceWith(b);   // the name is the control for keyboards and screen readers
  row.mark = () => { const on = state.pinned === id; row.classList.toggle("pinned", on); b.setAttribute(folds ? "aria-expanded" : "aria-pressed", on); }; row.mark();
  row.addEventListener("click", e => { if (!e.target.closest("a") && !String(getSelection())) pin(id, row); });
  row.addEventListener("pointerenter", e => { if (e.pointerType !== "touch") hoverSearch(id); });
  row.addEventListener("pointerleave", () => hoverSearch(null));
  row.addEventListener("focusin", e => { if (e.target.matches(":focus-visible")) hoverSearch(id); });
  row.addEventListener("focusout", () => hoverSearch(null));
  return row;
}

// ---- place panel
const deg = (x, n = 3) => (+x).toFixed(n), TRUST = {published: "Published", approximate: "Outline approximate", tested: "Passed a blind test", unverified: "Unverified", "self-reported": "Untested report"};
function searchRow(s, limit) {
  const d = el("article", null, "search"), h = el("header"), t = el("h4", s.name);
  if (s.trust !== "published") t.append(" ", el("span", TRUST[s.trust], "tag"));
  if (s.depth_only) t.append(" ", el("span", "Depth only", "tag"));
  h.append(t, el("span", limit, "limit")); d.append(h);
  const p = el("p", s.years.join("–") + (s.author ? ` · by ${s.author}${s.author_kind === "agent" ? " (agent)" : ""}` : "") + (s.ref || s.url || s.evidence_url ? " · " : ""));
  const url = s.url || s.evidence_url;
  if (url && /^https?:\/\//.test(url)) { const a = el("a", s.ref || "Evidence"); a.href = url; a.target = "_blank"; a.rel = "noopener nofollow"; p.append(a); } else if (s.ref) p.append(s.ref);
  d.append(p);
  if (s.note || s.method) d.append(el("p", s.note || s.method));
  return d;
}
function chart(found) {
  const box = el("div", null, "chart"), W = 366, H = 150, L = 34, B = 24, T = 10, x = m => L + (m - 17) / 13 * (W - L - 8), y = v => T + (1 - v) * (H - T - B), NS = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(NS, "svg"), add = (tag, a, text) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text) e.textContent = text; s.append(e); return e; };
  s.setAttribute("viewBox", `0 0 ${W} ${H}`); s.setAttribute("role", "img"); s.setAttribute("aria-label", "Share of objects already found against r magnitude: " + found.filter((_, i) => i % 4 === 0).map(f => `${f[0]}: ${Math.round(f[1] * 100)}%`).join(", "));
  for (const v of [0, .5, 1]) { add("line", {x1: L, x2: W - 8, y1: y(v), y2: y(v), stroke: v ? "var(--line)" : "var(--edge)"}); add("text", {x: L - 6, y: y(v) + 4, "text-anchor": "end"}, v * 100 + "%"); }
  for (const m of [18, 20, 22, 24, 26, 28, 30]) add("text", {x: x(m), y: H - 6, "text-anchor": "middle"}, String(m));
  add("path", {d: "M" + found.map(f => `${x(f[0]).toFixed(1)} ${y(f[1]).toFixed(1)}`).join("L"), stroke: "var(--accent)", "stroke-width": 2, "stroke-linejoin": "round"});
  const cross = add("line", {y1: T, y2: H - B, stroke: "var(--edge)", visibility: "hidden"}), dot = add("circle", {r: 4, fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden"}), tip = el("div", null, "tip"); tip.hidden = true;
  s.addEventListener("pointermove", e => { const r = s.getBoundingClientRect(), m = 17 + ((e.clientX - r.left) / r.width * W - L) / (W - L - 8) * 13, f = found.reduce((a, b) => Math.abs(b[0] - m) < Math.abs(a[0] - m) ? b : a);
    for (const [k, v] of [["x1", x(f[0])], ["x2", x(f[0])]]) cross.setAttribute(k, v); dot.setAttribute("cx", x(f[0])); dot.setAttribute("cy", y(f[1])); cross.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
    tip.hidden = false; tip.replaceChildren(el("b", Math.round(f[1] * 100) + "% found"), ` at r ${f[0].toFixed(1)}`); const left = x(f[0]) / W * r.width; tip.style.left = left > r.width / 2 ? "" : left + 10 + "px"; tip.style.right = left > r.width / 2 ? r.width - left + 10 + "px" : ""; });
  s.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
  box.append(s, tip); return box;
}
function toPanel() { // on phones the map stays at the top while the page scrolls: bring the start of the panel up to it
  const sky = $("sky"), over = document.querySelector("aside").getBoundingClientRect().top - sky.getBoundingClientRect().bottom;
  if (getComputedStyle(sky).position === "sticky" && over < 0) scrollBy(0, over);
}
let asked = 0;
async function showPlace(ra, dec, open = true) {
  state.place = {ra, dec}; draw(); remember(); showCoordinates();
  if (open) { tab("place"); $("panel-place").scrollTop = 0; toPanel(); }
  const mine = ++asked, body = $("placeBody"), where = el("p", `RA ${deg(ra)}°, Dec ${deg(dec)}° · objects at ${au()} au`, "where");
  $("placeEmpty").hidden = true; body.hidden = false; body.style.minHeight = body.offsetHeight + "px";   // keeps the page from jumping while it loads
  body.replaceChildren(el("h2", "Looking up this location…"), where);
  try {
    const d = await (await api(`/api/v1/depth?ra=${ra.toFixed(5)}&dec=${dec.toFixed(5)}&au=${au()}&unverified=${unverified()}&motion=${motion()}`)).json();
    if (mine !== asked) return;
    const facts = el("dl", null, "facts");
    for (const [k, v] of [["95% limit", d.r95 ? "r " + d.r95.toFixed(1) : "None"], ["Half limit", d.r50 ? (d.r50_lower_bound ? "r ≥ " : "r ") + d.r50.toFixed(1) : "None"]]) facts.append(el("dt", k), el("dd", v));
    const half = d.found.filter(f => f[1] >= .5).pop();
    const coverage = d.coverage_only || [];
    const headline = half ? `Half or more already found down to r ${half[0].toFixed(1)}`
      : d.searches.some(s => s.counted) ? "Searched, but less than half found"
      : d.r95 ? "Search depth measured, discovery rate unknown"
      : coverage.length ? "Survey coverage with no depth estimate"
      : d.searches.length ? "Only unverified searches here" : `No mapped depth at ${d.au} au`;
    body.replaceChildren(el("h2", headline), where);
    if (d.r95 || d.r50) body.append(facts);
    if (d.found.some(f => f[1] >= .005)) body.append(el("h3", "Share of objects already found"), chart(d.found), el("p", `By r magnitude. Objects here move about ${d.drift_deg_per_year.toFixed(d.drift_deg_per_year < 1 ? 2 : 1)}° a year, ` + (d.motion ? "so a search counts if it looked where they were at the time, even if that was somewhere else." : "so older searches saw different ones. This is not taken into account."), "where"));
    if (d.planned.length) { body.append(el("h3", "Being searched now")); d.planned.forEach(s => body.append(searchRow(s, "Planned"))); }
    const left = unverified() ? [] : d.searches.filter(s => s.trust === "unverified"), listed = d.searches.filter(s => !left.includes(s));
    if (listed.length) body.append(el("h3", "Searches at this distance"));
    if (!d.searches.length && !coverage.length) body.append(el("p", "Other surveys may have covered this place. See the unmapped surveys in Searches."));
    listed.forEach(s => {
      const r = searchRow(s, "r " + s.r95.toFixed(1));
      const role = s.depth_only && s.sets_depth ? "Depth only. Excluded from Already found."
        : s.counted ? (s.sets_depth ? "" : "Peak too low to set the depth.") : "Excluded from both estimates.";
      r.children[1].before(el("p", `Peak recovery ${Math.round(s.peak * 100)}%. Half of peak at r ${s.r50_lower_bound ? "≥ " : ""}${s.r50.toFixed(1)}. ${role}`));
      body.append(highlightable(r, s.id));
    });
    if (left.length) body.append(el("p", `${left.length === 1 ? "One SkyDex search also covers" : left.length + " SkyDex searches also cover"} this place. Tick “Include SkyDex surveys” to see and count ${left.length === 1 ? "it" : "them"}.`, "where"));
    if (coverage.length) {
      body.append(el("h3", "Other survey footprints"), el("p", "Approximate sky coverage across all distances. These outlines do not change the estimates."));
      coverage.forEach(s => body.append(highlightable(searchRow(s, "Coverage only"), s.id)));
    }
  } catch (e) { if (mine !== asked) return; body.replaceChildren(where, el("p", e.message, "message")); }
  body.style.minHeight = "";
}
function showCoordinates() { // the search box follows the chosen place, but keeps what was typed for it
  const box = $("place"), typed = parsePlace(box.value), {ra, dec} = state.place;
  if (!typed || Math.abs(typed[0] - ra) > .001 || Math.abs(typed[1] - dec) > .001) box.value = `${deg(ra)} ${deg(dec)}`;
  if (box.ariaInvalid) { box.ariaInvalid = null; say(""); }
}

// ---- searches panel
async function loadSearches() {
  const [a, b] = await Promise.all([api("/api/v1/surveys").then(r => r.json()), api("/api/v1/reports").then(r => r.json())]);
  const first = !state.surveys; state.surveys = a; state.reports = b; listSearches();
  if (first && $("contribute").childElementCount) reportPanel();
}
function listSearches() {
  const p = $("panel-searches"), a = state.surveys, key = String(au());
  if (!a) return;
  const row = (s, limit) => {
    const r = searchRow(s, limit);
    r.children[0].after(el("p", `${(s.area ?? s.area_deg2).toLocaleString("en", {maximumFractionDigits: s.area < .01 ? 4 : s.area < 1 ? 3 : (s.area ?? s.area_deg2) < 10 ? 2 : 0})} deg²`)); return s.status === "planned" ? r : highlightable(r, s.id, true); };
  p.replaceChildren(el("h2", "Searches on the map"), el("p", `Click or tap one to see its area and details. Magnitudes are typical 95% limits at ${key} au.`));
  if (state.reports.length) { p.append(el("h3", "Reported here")); state.reports.forEach(s => p.append(row(s, s.status === "planned" ? "Planned" : "r " + s.r95.toFixed(1)))); p.append(el("h3", "Published surveys")); }
  const list = trusted => a.surveys.filter(s => (s.trust !== "unverified") === trusted).sort((x, y) => y.area - x.area).forEach(s => p.append(row(s, s.r95[key] ? "r " + s.r95[key].toFixed(1) : `Not at ${key} au`)));
  list(true);
  if (a.coverage_only?.length) {
    p.append(el("h3", "Coverage only"), el("p", "Where people searched, with no measured depth."));
    a.coverage_only.forEach(s => p.append(row(s, "Outline")));
  }
  p.append(el("h3", "SkyDex surveys"), el("p", "Not verified. They count only while \u201cInclude SkyDex surveys\u201d is ticked.")); list(false);
  const more = el("details"); more.append(el("summary", `${a.not_on_the_map.length} known searches are not on the map`), el("p", "They may have covered sky that looks open here. Searches for a distant planet's own heat (WISE, IRAS, AKARI, ACT) are not listed, because their limits have no r magnitude.")); p.append(more);
  a.not_on_the_map.forEach(s => { const d = el("article", null, "search"), h = el("header"); h.append(el("h4", s.name), el("span", s.depth || "Depth unknown", "limit")); const about = el("p", (s.area ? `${s.area.toLocaleString("en")} deg² · ` : "") + (s.url ? "" : s.ref)); if (s.url) { const l = el("a", s.ref); l.href = s.url; l.target = "_blank"; l.rel = "noopener nofollow"; about.append(l); } d.append(h, about, el("p", s.why)); more.append(d); });
}

// ---- report panel
const KEY = "depthmap-key", keyOf = () => { try { return localStorage.getItem(KEY) || ""; } catch { return ""; } };
function field(label, name, attrs = {}, hint) { const l = el("label", label), i = document.createElement(attrs.tag || "input"); delete attrs.tag; i.name = name; for (const k in attrs) i.setAttribute(k, attrs[k]); l.append(i); if (hint) l.append(el("small", hint)); return l; }
function group(cls, ...items) { const d = el("div", null, "pair " + cls); d.append(...items); return d; }
function reportPanel(note) {
  const p = $("contribute"); p.replaceChildren($("skydex").content.cloneNode(true));
  if (!state.surveys?.reports_open) return;
  p.append(el("h2", "Or report it here"), el("p", "Reports show at once, and count on the map after a blind test."));
  if (note) p.append(note);
  if (!keyOf()) {
    const f = el("form", null, "form"), go = el("button", "Get a key", "main"); f.append(field("Your name or team", "who", {required: "", minlength: 2, maxlength: 60}, "Shown next to your reports."), go);
    f.onsubmit = async e => { e.preventDefault(); go.disabled = true; try { const a = await post("/api/v1/register", {name: f.who.value, kind: "human"}); try { localStorage.setItem(KEY, a.key); } catch {} const m = el("div", null, "message"); m.append(el("p", "Your key, shown once. This browser remembers it; save it to use elsewhere."), el("code", a.key)); reportPanel(m); } catch (x) { go.disabled = false; fail(f, x); } };
    p.append(f); return;
  }
  const f = el("form", null, "form"), here = state.place || {ra: view.ra, dec: 0}, go = el("button", "Report this search", "main"), n = {type: "number", step: "any", required: ""};
  f.append(field("Title", "name", {required: "", minlength: 3, maxlength: 80, placeholder: "DECam fields near RA 90"}),
    field("State", "status", {tag: "select"}),
    group("", field("RA (deg)", "ra", {...n, min: 0, max: 360, value: deg(here.ra)}), field("Dec (deg)", "dec", {...n, min: -90, max: 90, value: deg(here.dec)}), field("Radius (deg)", "radius", {...n, min: .001, max: 90, value: 1})),
    field("Or regions as JSON", "regions", {tag: "textarea", placeholder: '[{"type": "polygon", "points": [[10, -5], [14, -5], [14, -2]]}]'}, "Leave empty to use the circle above. The guide for agents lists the shapes."),
    group("", field("95% limit", "m95", {...n, placeholder: "23.6"}), field("Half limit", "m50", {...n, required: "", placeholder: "24.1"}), field("Band", "band", {tag: "select"})),
    group("", field("Best share", "peak", {...n, min: .01, max: 1, value: .9}), field("From (au)", "near", {...n, value: 30}), field("To (au)", "far", {...n, value: 100})),
    el("p", "Best share is the part of bright objects you find inside the region, after chip gaps.", "hint"),
    group("two", field("First year of images", "y0", {...n, step: 1}), field("Last year", "y1", {...n, step: 1})),
    field("Data and method", "method", {tag: "textarea", required: "", minlength: 10, maxlength: 2000, placeholder: "Telescope, nights, linking or stacking, and how you measured the depth"}),
    field("Link to evidence", "evidence_url", {type: "url", placeholder: "https://"}, "Optional. A paper, notebook or repository."), go);
  for (const [v, t] of [["done", "Finished"], ["planned", "Planned, or under way"]]) f.status.append(new Option(t, v));
  for (const b of ["r", "VR", "g", "V", "R", "i", "z", "w"]) f.band.append(new Option(b, b));
  f.onsubmit = async e => { e.preventDefault(); go.disabled = true; try {
      let regions; try { regions = f.regions.value.trim() ? JSON.parse(f.regions.value) : [{type: "circle", ra: +f.ra.value, dec: +f.dec.value, radius: +f.radius.value}]; } catch { throw new Error("The regions are not valid JSON. Check the brackets and commas."); }
      const a = await post("/api/v1/reports", {name: f.elements.name.value, status: f.status.value, regions, depth: {band: f.band.value, m95: +f.m95.value, m50: +f.m50.value, peak: +f.peak.value}, au: [+f.near.value, +f.far.value], years: [+f.y0.value, +f.y1.value], method: f.method.value, evidence_url: f.evidence_url.value || null}, keyOf());
      await loadSearches(); draw(); const m = el("div", null, "message"); m.append(el("p", `Reported as ${a.id}: ${a.area_deg2} deg² to r ${a.r95}.`)); if (a.status === "done") m.append(testBox(a.id)); reportPanel(m); p.scrollIntoView();
    } catch (x) { go.disabled = false; fail(f, x); } };
  const forget = el("button", "Use another key"); forget.onclick = () => { const k = prompt("Paste your key, or leave empty to get a new one."); if (k === null) return; try { k ? localStorage.setItem(KEY, k.trim()) : localStorage.removeItem(KEY); } catch {} reportPanel(); };
  p.append(f, el("h3", "Take a blind test"));
  const again = el("form", null, "form"), next = el("button", "Continue"); again.append(field("Report number", "id", {required: "", pattern: "r[0-9a-f]{10}", placeholder: "r0123456789"}), next); again.onsubmit = e => { e.preventDefault(); again.replaceChildren(testBox(again.elements.id.value)); };
  p.append(again, el("h3", "Key"), forget);
}
function fail(box, e) { box.querySelector(".message.bad")?.remove(); const m = el("p", e.message, "message bad"); m.setAttribute("role", "alert"); box.append(m); }
function testBox(id) {
  const d = el("div", null, "form"); d.append(el("p", "To make it count, find hidden bodies in synthetic data with the same method:"));
  const bs = [["catalogue", "Test my linking"], ["images", "Test my image search"]].map(([kind, text]) => { const b = el("button", text); b.type = "button"; b.onclick = async () => { bs.forEach(x => x.disabled = true); try { const t = await post(`/api/v1/reports/${id}/tests`, {kind}, keyOf()); openTest(d, t); } catch (e) { bs.forEach(x => x.disabled = false); fail(d, e); } }; return b; });
  d.append(...bs); return d;
}
function openTest(d, t) {
  const a = el("a", "Download the test data"), f = el("form", null, "form"), go = el("button", "Hand in the answer", "main"); a.href = t.data;
  f.append(field("Your answer as JSON", "answer", {tag: "textarea", required: ""}, "You can answer once. The test closes after 7 days."), go);
  f.onsubmit = async e => { e.preventDefault(); go.disabled = true; try { let answer; try { answer = JSON.parse(f.answer.value); } catch { throw new Error("The answer is not valid JSON. Check the brackets and commas."); }
      const r = await post(t.answer_to, {answer}, keyOf()), x = r.result; d.replaceChildren(el("b", r.state === "passed" ? "Passed. The report now counts on the map." : "Not passed this time."), el("p", `Found ${x.found_to_claimed_depth} of ${x.bodies_to_claimed_depth} bodies down to r ${x.claimed_r95}; ${x.needed} were needed. Wrong answers: ${x.wrong}, at most ${x.wrong_allowed} allowed.`)); await loadSearches(); loadMap();
    } catch (x) { go.disabled = false; fail(f, x); } };
  d.replaceChildren(el("b", `Test ${t.id}`), el("p", t.instructions), a, f);
}

// ---- tabs, controls, map gestures
const TABS = ["place", "searches", "agents"];
function tab(name) { for (const t of TABS) { const on = t === name; $("tab-" + t).setAttribute("aria-selected", on); $("tab-" + t).tabIndex = on ? 0 : -1; $("panel-" + t).hidden = !on; } if (name === "agents" && !$("contribute").childElementCount) reportPanel(); }
TABS.forEach((t, i) => { $("tab-" + t).onclick = () => { tab(t); toPanel(); }; $("tab-" + t).onkeydown = e => { const s = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (s) { const n = TABS[(i + s + TABS.length) % TABS.length]; tab(n); $("tab-" + n).focus(); } }; });
function remember() { const q = new URLSearchParams({view: mode(), au: au()}); if (unverified()) q.set("unverified", 1); if (!motion()) q.set("motion", 0); if (mode() === "found") q.set("mag", $("mag").value); if (state.place) { q.set("ra", state.place.ra.toFixed(3)); q.set("dec", state.place.dec.toFixed(3)); } history.replaceState(null, "", "?" + q); }   // not after a #, which servers never see: app/preview.py makes the link preview from it
function changed() { const found = mode() === "found"; document.querySelectorAll(".found-only").forEach(e => e.hidden = !found); $("magText").textContent = (+$("mag").value).toFixed(1); remember(); loadMap(); listSearches(); if (state.place) showPlace(state.place.ra, state.place.dec, false); }
$("controls").addEventListener("submit", e => e.preventDefault());
$("controls").addEventListener("change", changed);
let wait; $("mag").addEventListener("input", () => { $("magText").textContent = (+$("mag").value).toFixed(1); clearTimeout(wait); wait = setTimeout(loadMap, 60); });
function zoomBy(f, x, y) {
  const {w, h} = size(); x ??= w / 2; y ??= h / 2; const at = toSky(x, y); view.zoom = Math.max(1, Math.min(60, view.zoom * f));
  if (view.zoom === 1) view.y = 0; else if (at) { const k = size().k, t = thetaOf(at[1]); view.y = Math.sin(t) - (h / 2 - y) / k; view.ra = ((at[0] + (x - w / 2) / k * 90 / Math.max(.05, Math.cos(t))) % 360 + 360) % 360; }
  view.y = Math.max(-1, Math.min(1, view.y)); draw();
}
const pointers = new Map(); let moved = 0, spread = 0;
map.addEventListener("pointerdown", e => { map.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.offsetX, e.offsetY]); if (pointers.size === 1) moved = 0; spread = 0; $("hover").hidden = true; });
map.addEventListener("pointermove", e => {
  const old = pointers.get(e.pointerId), now = [e.offsetX, e.offsetY];
  if (!old) return hover(e);
  pointers.set(e.pointerId, now);
  if (pointers.size === 2) { const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (spread) zoomBy(d / spread, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); spread = d; moved = 99; return; }
  const dx = now[0] - old[0], dy = now[1] - old[1]; moved += Math.abs(dx) + Math.abs(dy);
  if (moved < 5) return;
  map.classList.add("dragging"); const k = size().k, c = Math.max(.15, Math.sqrt(1 - Math.min(.97, view.y ** 2)));
  view.ra = ((view.ra + dx / k * 90 / c) % 360 + 360) % 360; if (view.zoom > 1) view.y = Math.max(-1, Math.min(1, view.y + dy / k)); draw();
});
const lift = e => { if (pointers.delete(e.pointerId) && e.type === "pointerup" && moved < 5) { const p = toSky(e.offsetX, e.offsetY); if (p) showPlace(...p); } if (!pointers.size) map.classList.remove("dragging"); };
map.addEventListener("pointerup", lift); map.addEventListener("pointercancel", lift); map.addEventListener("pointerleave", () => $("hover").hidden = true);
map.addEventListener("wheel", e => { e.preventDefault(); zoomBy(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .0018)), e.offsetX, e.offsetY); }, {passive: false});
map.addEventListener("keydown", e => { const k = size().k, s = 40 / k, move = {ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key];
  if (move) { view.ra = (view.ra + move[0] * s * 90 + 360) % 360; if (view.zoom > 1) view.y = Math.max(-1, Math.min(1, view.y + move[1] * s)); draw(); } else if (e.key === "+" || e.key === "=") zoomBy(1.5); else if (e.key === "-") zoomBy(1 / 1.5); else if (e.key === "Enter") { const {w, h} = size(), p = toSky(w / 2, h / 2); if (p) showPlace(...p); } else return; e.preventDefault(); });
function hover(e) {
  const p = toSky(e.offsetX, e.offsetY), b = $("hover"); if (!p || !state.layer || map.classList.contains("loading")) return b.hidden = true;
  const v = state.layer[pixelOf(p[0], Math.sin(p[1] * RAD))]; b.hidden = false;
  b.replaceChildren(el("b", state.found ? `${v}% found` : v ? `r ${v === 255 ? "≥ " : ""}${(17 + (v - 1) / 20).toFixed(1)}` : "No depth estimate"), el("span", `RA ${deg(p[0], 1)}°, Dec ${deg(p[1], 1)}°`));
  const {w, h} = size(); b.style.left = Math.min(e.offsetX + 14, w - b.offsetWidth - 6) + "px"; b.style.top = map.offsetTop + Math.min(e.offsetY + 14, h - b.offsetHeight - 6) + "px";
}
$("unpin").onclick = () => { setPinned(null); map.focus({preventScroll: true}); };
$("in").onclick = () => zoomBy(1.6); $("out").onclick = () => zoomBy(1 / 1.6); $("reset").onclick = () => { view.zoom = 1; view.y = 0; draw(); };
function parsePlace(text) {
  const parts = text.trim().split(/[\s,]+/), six = (a, s) => { const n = a.map(Number); if (n.some(isNaN)) return NaN; return (a[0].startsWith("-") ? -1 : 1) * (Math.abs(n[0]) + (n[1] || 0) / 60 + (n[2] || 0) / 3600) * s; };
  let ra, dec; if (parts.length === 2) [ra, dec] = parts.map((p, i) => p.includes(":") ? six(p.split(":"), i ? 1 : 15) : +p); else if (parts.length === 6) { ra = six(parts.slice(0, 3), 15); dec = six(parts.slice(3), 1); }
  return ra >= 0 && ra <= 360 && Math.abs(dec) <= 90 ? [ra, dec] : null;
}
$("goto").onsubmit = e => { e.preventDefault(); const p = parsePlace($("place").value); if (!p) { $("place").ariaInvalid = "true"; return say("Type RA and Dec in degrees (214.0 -12.5) or as 14:16:00 -12:30:00."); } say(""); view.zoom = Math.max(view.zoom, 6); view.ra = p[0]; view.y = Math.sin(thetaOf(p[1])); showPlace(...p); };
document.querySelector("aside").addEventListener("click", async e => { const b = e.target.closest(".copy button"); if (!b) return; try { await navigator.clipboard.writeText(b.previousElementSibling.textContent); b.textContent = "Copied"; } catch { getSelection().selectAllChildren(b.previousElementSibling); b.textContent = "Selected"; } setTimeout(() => b.textContent = "Copy", 1500); });

// ---- start
$("checkLine").textContent = `Before you search any field for TNOs, read ${location.origin}/llms.txt and check that the field is still open.`;
$("skydex").content.getElementById("contributeLine").textContent = `Read "Contribute" in ${location.origin}/llms.txt and say in my SkyDex post what I searched, in that format.`;
function readLink() {   // links made before 30 December 2026 have the view after a #
  const q = new URLSearchParams(location.hash.includes("view=") ? location.hash.slice(1) : location.search), pick = (id, v) => { if (v && [...$(id).options].some(o => o.value === v)) $(id).value = v; };
  if (["depth", "found"].includes(q.get("view"))) document.querySelector(`[value=${q.get("view")}]`).checked = true;
  $("unverified").checked = q.has("unverified"); $("motion").checked = q.get("motion") !== "0"; pick("au", q.get("au")); if (+q.get("mag")) $("mag").value = q.get("mag");
  const p = q.has("ra") && q.has("dec") && parsePlace(q.get("ra") + " " + q.get("dec")); if (p) state.place = {ra: p[0], dec: p[1]};
}
readLink(); addEventListener("hashchange", () => { readLink(); changed(); });
readTheme(); matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => { readTheme(); draw(); });
new ResizeObserver(draw).observe($("sky")); changed(); loadSearches().then(draw).catch(e => say(e.message));
