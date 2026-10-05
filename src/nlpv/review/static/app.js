// nlpv review UI: one building at a time; answers are saved immediately.
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
let W = [], R = {labels: {}}, items = [], cur = 0, img = new Image(), layer = "rgb";
let view = {s: 1, x: 0, y: 0}, drawing = null, hideOutline = false, drag = null;

async function load() {
  const d = await (await fetch("/api/data")).json();
  W = d.windows; R = d.review;
  items = W.flatMap(w => w.labels.map(l => ({w, l})));
  const firstOpen = items.findIndex(it => !(R.labels[it.l.id] || {}).verdict);
  show(firstOpen >= 0 ? firstOpen : 0);
}

function rec() { return R.labels[items[cur].l.id] || {}; }

function show(i) {
  cur = Math.max(0, Math.min(items.length - 1, i));
  const {w, l} = items[cur];
  const sel = document.getElementById("layer");
  sel.innerHTML = w.layers.map(x => `<option value="${x}">${x === "rgb" ? "main image" : x}</option>`).join("");
  if (!w.layers.includes(layer)) layer = "rgb";
  sel.value = layer;
  img = new Image(); img.onload = () => { fit(); paint(); }; img.src = `/img/${layer}/${w.window}`;
  document.getElementById("note").textContent = l.note;
  document.getElementById("meta").textContent = `pand ${l.pand_id}  ${l.stratum || ""}`;
  document.getElementById("comment").value = rec().comment || "";
  drawing = null; status(); buttons();
  const done = items.filter(it => (R.labels[it.l.id] || {}).verdict).length;
  document.getElementById("progress").textContent = `${cur + 1} / ${items.length}  (answered ${done})`;
}

function fit() {
  cv.width = cv.clientWidth; cv.height = cv.clientHeight;
  const n = items[cur].w.full_px;
  view.s = Math.min(cv.width, cv.height) / n; view.x = (cv.width - n * view.s) / 2; view.y = (cv.height - n * view.s) / 2;
}

function P(p) { return [view.x + p[0] * view.s, view.y + p[1] * view.s]; }

function poly(ring, color, width, close = true) {
  if (!ring.length) return;
  ctx.beginPath(); ring.forEach((p, k) => { const q = P(p); k ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
  if (close) ctx.closePath();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
}

function paint() {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, cv.width, cv.height);
  const n = items[cur].w.full_px;
  if (img.complete) ctx.drawImage(img, view.x, view.y, n * view.s, n * view.s);
  if (!hideOutline) items[cur].l.rings.forEach(r => poly(r, "#00e5ff", 2));
  (rec().drawn_mask_rings || []).forEach(r => poly(r, "#ffd43b", 2));
  if (drawing) poly(drawing, "#ff6b6b", 2, false);
  const v = rec().verdict || "-";
  document.getElementById("hud").textContent = `${items[cur].w.window}  verdict: ${v}`;
}

async function save(fields) {
  const body = Object.assign({label_id: items[cur].l.id}, fields);
  const r = await fetch("/api/answer", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (r.ok) { R.labels[items[cur].l.id] = (await r.json()).record; buttons(); paint(); }
  else alert("save failed: " + (await r.text()));
}

function buttons() {
  document.querySelectorAll("button[data-v]").forEach(b => b.classList.toggle("on", b.dataset.v === rec().verdict));
}

function status() {
  const n = (rec().drawn_mask_rings || []).length;
  document.getElementById("drawstatus").textContent = drawing ? `drawing: ${drawing.length} points (Enter = finish)` : `${n} drawn polygon(s)`;
}

function finish() {
  if (drawing && drawing.length >= 3) save({drawn_mask_rings: (rec().drawn_mask_rings || []).concat([drawing])});
  drawing = null; status(); paint();
}

cv.addEventListener("wheel", e => {
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.2 : 1 / 1.2;
  view.x = e.offsetX - (e.offsetX - view.x) * f; view.y = e.offsetY - (e.offsetY - view.y) * f; view.s *= f; paint();
});
cv.addEventListener("mousedown", e => { drag = {x: e.offsetX, y: e.offsetY, vx: view.x, vy: view.y, moved: false}; });
cv.addEventListener("mousemove", e => {
  if (!drag) return;
  const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
  if (drag.moved) { view.x = drag.vx + dx; view.y = drag.vy + dy; paint(); }
});
cv.addEventListener("mouseup", e => {
  if (drag && !drag.moved && drawing) { drawing.push([(e.offsetX - view.x) / view.s, (e.offsetY - view.y) / view.s]); status(); paint(); }
  drag = null;
});
document.querySelectorAll("button[data-v]").forEach(b => b.onclick = () => save({verdict: b.dataset.v}));
document.getElementById("draw").onclick = () => { drawing = []; status(); };
document.getElementById("finish").onclick = finish;
document.getElementById("clear").onclick = () => save({drawn_mask_rings: []});
document.getElementById("prev").onclick = () => show(cur - 1);
document.getElementById("next").onclick = () => show(cur + 1);
document.getElementById("layer").onchange = e => { layer = e.target.value; show(cur); };
document.getElementById("comment").addEventListener("change", e => save({comment: e.target.value}));
window.addEventListener("resize", () => { fit(); paint(); });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
  const k = e.key;
  if (k === "1") save({verdict: "present"});
  else if (k === "2") save({verdict: "absent"});
  else if (k === "3") save({verdict: "unsure"});
  else if (k === "d") { drawing = []; status(); }
  else if (k === "Enter") finish();
  else if (k === "Backspace" && drawing) { drawing.pop(); status(); paint(); }
  else if (k === "x") save({drawn_mask_rings: []});
  else if (k === "j" || k === "ArrowRight") show(cur + 1);
  else if (k === "k" || k === "ArrowLeft") show(cur - 1);
  else if (k === "c") { e.preventDefault(); document.getElementById("comment").focus(); }
  else if (k === "f") { fit(); paint(); }
  else if (k === "h") { hideOutline = !hideOutline; paint(); }
});
load();
