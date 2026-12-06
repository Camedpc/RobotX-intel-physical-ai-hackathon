/* RobotX presentation — inspect-and-sort visuals, driven by a replay of real scans.
 *
 * data/replay/ (built by tools/build_replay.py) holds, for each scan, the brick pose in every frame and the
 * six-face maps (photo, anomaly heat) as known "so far" every few frames. The page plays them back in real time:
 * the two bricks are drawn from the tracked camera pose (rotation and distance) and fill in as the maps arrive.
 * No dependencies, no build step.
 */
(() => {
'use strict';

const REPLAY = 'data/replay/';
const K = 3;                        // face canvas pixels per atlas texel
const CELL = 8;                     // anomaly dot grid, in texels (4 texels per mm)
const BUDGET_S = 240;               // 4-minute talk
const STAGES = ['idle', 'scan1', 'flip', 'scan2', 'decide', 'place'];
const FLIP_INSTRUCTION = 'Flip the brick upside down.';
const DEFAULTS = {
  instrDefect: 'Put the defective block in the left bin.',
  instrClean: 'Put the clean block in the right bin.',
};

const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = (p) => p * p * (3 - 2 * p);

// ───────────────────────── small 3×3 / quaternion helpers (row-major) ─────────────────────────
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const mul = (A, B) => { const C = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j]; return C; };
const mv = (A, v) => [A[0] * v[0] + A[1] * v[1] + A[2] * v[2], A[3] * v[0] + A[4] * v[1] + A[5] * v[2], A[6] * v[0] + A[7] * v[1] + A[8] * v[2]];
const rotX = (a) => [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];
const rotY = (a) => [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
/** Smallest rotation that brings direction t onto the optical axis (+z): the brick is drawn at the image centre. */
function centring(t) {
  const n = Math.hypot(...t), u = t.map((x) => x / n), ax = [u[1], -u[0], 0], s = Math.hypot(ax[0], ax[1]), c = u[2];
  if (s < 1e-9) return I3;
  const x = ax[0] / s, y = ax[1] / s, C = 1 - c;
  return [c + x * x * C, x * y * C, y * s, x * y * C, c + y * y * C, -x * s, -y * s, x * s, c];
}
function toQuat(m) {
  const tr = m[0] + m[4] + m[8]; let w, x, y, z;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = s / 4; x = (m[7] - m[5]) / s; y = (m[2] - m[6]) / s; z = (m[3] - m[1]) / s; }
  else if (m[0] > m[4] && m[0] > m[8]) { const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2; w = (m[7] - m[5]) / s; x = s / 4; y = (m[1] + m[3]) / s; z = (m[2] + m[6]) / s; }
  else if (m[4] > m[8]) { const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2; w = (m[2] - m[6]) / s; x = (m[1] + m[3]) / s; y = s / 4; z = (m[5] + m[7]) / s; }
  else { const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2; w = (m[3] - m[1]) / s; x = (m[2] + m[6]) / s; y = (m[5] + m[7]) / s; z = s / 4; }
  return [w, x, y, z];
}
function fromQuat([w, x, y, z]) {
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}
function slerp(a, b, t) {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; if (d < 0) { b = b.map((v) => -v); d = -d; }
  if (d > 0.9995) return a.map((v, i) => v + (b[i] - v) * t);
  const th = Math.acos(d), s = Math.sin(th), ka = Math.sin((1 - t) * th) / s, kb = Math.sin(t * th) / s;
  return a.map((v, i) => ka * v + kb * b[i]);
}

// ───────────────────────── replay data ─────────────────────────
let D = null;                       // replay.json
let poses = [];                     // per scan: per frame {R (centred), d} with untrusted frames holding the last trusted pose
const images = {};                  // file name → decoded Image
let NX = 0, NY = 0, FACES = [], lo = 0, hi = 1, tau = 1, zoom = 1;

async function load() {
  D = await (await fetch(REPLAY + 'replay.json')).json();
  [NX, NY] = D.atlas; FACES = Object.keys(D.faces);
  for (const f of FACES) {
    const q = D.faces[f], [x0, y0, x1, y1] = q.rect; q.w = x1 - x0; q.h = y1 - y0;
    q.centre = q.origin.map((o, i) => o + q.du[i] * q.w / 2 + q.dv[i] * q.h / 2);
  }
  poses = D.scans.map((s) => {
    let last = null; const out = [];
    for (const fr of s.frames) { if (fr.ok || !last) last = { R: mul(centring(fr.t), fr.R), d: Math.hypot(...fr.t) }; out.push(last); }
    return out;
  });
  // display range of the heat; the threshold is a placeholder until the pipeline has a calibrated one
  lo = D.heat.median; hi = D.heat.max; tau = lo + 0.6 * (hi - lo);
  const ds = poses.flat().map((p) => p.d).sort((a, b) => a - b), dmed = ds[ds.length >> 1];
  zoom = 0.8 * D.camera.height * dmed / (D.camera.fx * Math.hypot(D.brick.width, D.brick.width, D.brick.height));
  const names = D.scans.flatMap((s) => s.marks.flatMap((m) => [m.photo, m.heat]));
  await Promise.all(names.map((n) => new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(images[n] = im); im.onerror = bad; im.src = REPLAY + n; })));
  $('source').textContent = `data: replay of ${D.scans.length} recorded scans · heat ${D.key}`;
}

// ───────────────────────── maps: atlases → faces ─────────────────────────
const mkCanvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
let atlasPhoto, atlasHeat, atlasHot, hatch;
const views = { tex: {}, ano: {} };          // kind → face → 2d context
const worlds = [];
let stats = { max: NaN, coverage: 0 };

function buildWorld(el, kind) {
  el.innerHTML = '';
  const faces = {};
  for (const f of FACES) {
    const q = D.faces[f], cv = mkCanvas(q.w * K, q.h * K);
    cv.className = 'face'; cv.style.width = q.w + 'px'; cv.style.height = q.h + 'px';
    el.appendChild(cv); faces[f] = cv; views[kind][f] = cv.getContext('2d');
  }
  worlds.push({ el, faces });
}

/** Show the maps as they were at one moment of the replay (null = nothing seen yet). */
let shown;
function showMark(m) {
  if (m === shown) return; shown = m;
  const cp = atlasPhoto.getContext('2d', { willReadFrequently: true }), ch = atlasHeat.getContext('2d', { willReadFrequently: true });
  cp.clearRect(0, 0, NX, NY); ch.clearRect(0, 0, NX, NY);
  if (m) { cp.drawImage(images[m.photo], 0, 0); ch.drawImage(images[m.heat], 0, 0); }
  const P = cp.getImageData(0, 0, NX, NY).data, H = ch.getImageData(0, 0, NX, NY).data;
  // heat picture, as on the brick test bench (inspect_app.html): the photo in dim grey, the heat laid over it from
  // orange to pale yellow, more opaque as it rises; a spot seen but without a value yet is darker; unseen stays clear
  const img = new ImageData(NX, NY), o = img.data, lo2 = lo + 0.3 * (hi - lo);
  for (let i = 0; i < o.length; i += 4) {
    if (!P[i + 3]) continue;
    const gr = (P[i] * 0.3 + P[i + 1] * 0.59 + P[i + 2] * 0.11) * 0.5, a = H[i] ? clamp((H[i] / 255 - lo2) / (hi - lo2), 0, 1) : 0, b = H[i] ? gr : gr * 0.5;
    o[i] = b * (1 - a) + (231 + 24 * a) * a; o[i + 1] = b * (1 - a) + (102 + 122 * a) * a; o[i + 2] = b * (1 - a) + (36 + 102 * a) * a; o[i + 3] = 255;
  }
  atlasHot.getContext('2d').putImageData(img, 0, 0);
  let seenAll = 0, areaAll = 0, gmax = NaN;
  for (const f of FACES) {
    const q = D.faces[f], [x0, y0] = q.rect, W = q.w * K, Hh = q.h * K;
    for (const [c, src] of [[views.tex[f], atlasPhoto], [views.ano[f], atlasHot]]) { c.fillStyle = hatch; c.fillRect(0, 0, W, Hh); c.drawImage(src, x0, y0, q.w, q.h, 0, 0, W, Hh); }
    // statistics on 2 mm cells: coverage, and the highest cell mean of the heat
    for (let cy = 0; cy < q.h; cy += CELL) for (let cx = 0; cx < q.w; cx += CELL) {
      const cw = Math.min(CELL, q.w - cx), chh = Math.min(CELL, q.h - cy); let n = 0, sum = 0;
      for (let y = cy; y < cy + chh; y++) for (let x = cx; x < cx + cw; x++) {
        const i = ((y0 + y) * NX + x0 + x) * 4; if (P[i + 3]) seenAll++; if (H[i]) { n++; sum += H[i]; }
      }
      areaAll += cw * chh;
      if (n * 2 >= cw * chh && !(gmax >= sum / n / 255)) gmax = sum / n / 255;
    }
  }
  stats = { max: gmax, coverage: areaAll ? seenAll / areaAll : 0 };
  drawNet($('netTex'), 'tex'); drawNet($('netAno'), 'ano');
}

/** The brick's three axes as the camera sees them, coloured as in Blender; clicking it drops the rotation added by dragging. */
const AXIS_COL = { x: '#f0364f', y: '#7fc41a', z: '#2f83ee' };
function drawGizmo(cv, R) {
  const c = cv.getContext('2d'), S = cv.width, L = S * 0.34, hd = S * 0.1;
  c.clearRect(0, 0, S, S); c.lineCap = 'round'; c.lineJoin = 'round'; c.font = `bold ${S * 0.15}px LM, serif`; c.textAlign = 'center'; c.textBaseline = 'middle';
  const axes = ['x', 'y', 'z'].map((n, i) => ({ n, v: [R[i], R[3 + i], R[6 + i]] })).sort((a, b) => b.v[2] - a.v[2]);   // far ones first
  for (const { n, v } of axes) {
    const len = Math.hypot(v[0], v[1]), ux = len > 1e-6 ? v[0] / len : 0, uy = len > 1e-6 ? v[1] / len : 0;
    const x = S / 2 + v[0] * L, y = S / 2 + v[1] * L, h = Math.min(hd, len * L);          // the head shrinks when the axis points at the camera
    c.globalAlpha = v[2] > 0 ? 0.45 : 1; c.strokeStyle = c.fillStyle = AXIS_COL[n]; c.lineWidth = S * 0.035;
    c.beginPath(); c.moveTo(S / 2, S / 2); c.lineTo(x - ux * h * 0.6, y - uy * h * 0.6); c.stroke();
    c.beginPath(); c.moveTo(x, y); c.lineTo(x - ux * h - uy * h * 0.45, y - uy * h + ux * h * 0.45); c.lineTo(x - ux * h + uy * h * 0.45, y - uy * h - ux * h * 0.45); c.closePath(); c.fill();
    if (len < 0.15) { c.beginPath(); c.arc(x, y, S * 0.045, 0, 6.2832); c.fill(); }
    c.fillText(n.toUpperCase(), S / 2 + v[0] * (L + S * 0.1) + (len < 0.15 ? S * 0.1 : 0), S / 2 + v[1] * (L + S * 0.1));
  }
  c.globalAlpha = 1;
}

/** Unfolded maps, in the layout of the atlas: walls round the stud face, hollow face on the right. */
function drawNet(cv, kind) {
  const o = 2, k = 2; cv.width = NX * k + 2 * o; cv.height = NY * k + 2 * o;
  const c = cv.getContext('2d');
  for (const f of FACES) {
    const q = D.faces[f], [x0, y0] = q.rect;
    c.drawImage(views[kind][f].canvas, o + x0 * k, o + y0 * k, q.w * k, q.h * k);
    c.lineWidth = 2; c.strokeStyle = '#000'; c.strokeRect(o + x0 * k, o + y0 * k, q.w * k, q.h * k);   // shared edges coincide exactly
  }
}

const verdict = () => (stats.max >= tau ? 'defect' : 'clean');
const instruction = (v) => $(v === 'defect' ? 'instrDefect' : 'instrClean').value.trim();

// ───────────────────────── sequencing ─────────────────────────
let stage = 0, prog = 1, running = false, auto = false, autoWait = 0, t0 = null;
let U = I3, dragging = null;                  // extra rotation added by dragging, on top of the tracked pose
const nFrames = (s) => (D.scans[s] ? D.scans[s].frames.length : 0);
const duration = (k) => [0, nFrames(0) / 30, 2.6, nFrames(1) / 30, 1.6, 0.4][k] || 0.01;

function start(k) { stage = k; prog = 0; running = true; if (t0 === null) t0 = performance.now(); if (k === 1 || k === 3) U = I3; }   // a scan starts on the tracked pose
function advance() {
  if (!D) return;
  if (running) { prog = 1; running = false; return; }
  if (stage < STAGES.length - 1) start(stage + 1);
}
function jump(k) { stage = k; prog = 1; running = false; }
function reset() { jump(0); t0 = null; auto = false; U = I3; }
function tick(dt) {
  if (running) {
    prog = Math.min(1, prog + dt / duration(stage));
    if (prog >= 1) { running = false; autoWait = 0.7; }
  } else if (auto && stage < STAGES.length - 1) {
    autoWait -= dt; if (autoWait <= 0) start(stage + 1);
  }
}

/** What the replay shows at (stage, prog): the maps' moment, the pose, the frame index. */
function current() {
  const scanOf = { 1: 0, 3: 1 }[stage], last = (s) => { const m = D.scans[s] && D.scans[s].marks; return m && m.length ? m[m.length - 1] : null; };
  if (scanOf !== undefined && D.scans[scanOf]) {
    const n = nFrames(scanOf), k = Math.min(n - 1, Math.floor(prog * n)), marks = D.scans[scanOf].marks;
    let m = scanOf ? last(0) : null;
    for (const c of marks) { if (c.frame <= k) m = c; else break; }
    return { mark: m, pose: poses[scanOf][k], frame: k, n };
  }
  if (stage === 0) return { mark: null, pose: poses[0][0] };
  if (stage === 2 && poses[1]) {
    const a = poses[0][poses[0].length - 1], b = poses[1][0], p = ease(prog);
    return { mark: last(0), pose: { R: fromQuat(slerp(toQuat(a.R), toQuat(b.R), p)), d: a.d + (b.d - a.d) * p } };
  }
  const s = poses[1] ? 1 : 0;
  return { mark: last(s), pose: poses[s][poses[s].length - 1] };
}

// ───────────────────────── rendering ─────────────────────────
let persp = 1000;
function render() {
  if (!D) return;
  const cur = current();
  showMark(cur.mark);

  // bricks: every face is placed from the tracked pose, in the camera's own perspective
  const R = mul(U, cur.pose.R), d = cur.pose.d;
  for (const f of FACES) {
    const q = D.faces[f], X = mv(R, q.du), Y = mv(R, q.dv), N = mv(R, q.normal), T = mv(R, q.origin), C = mv(R, q.centre);
    const vis = N[0] * C[0] + N[1] * C[1] + N[2] * (C[2] + d) < 0;
    const m = `matrix3d(${X[0]},${X[1]},${-X[2]},0,${Y[0]},${Y[1]},${-Y[2]},0,${N[0]},${N[1]},${-N[2]},0,${T[0]},${T[1]},${persp - T[2] - d},1)`;
    for (const w of worlds) { const el = w.faces[f]; el.style.display = vis ? '' : 'none'; if (vis) el.style.transform = m; }
  }

  for (const g of document.querySelectorAll('.gizmo')) drawGizmo(g, R);

  // decision: the chosen instruction is highlighted
  const decided = stage > 4 || (stage === 4 && !running);
  const v = verdict();
  $('instrDefect').parentElement.classList.toggle('picked', decided && v === 'defect');
  $('instrClean').parentElement.classList.toggle('picked', decided && v === 'clean');

  // status line + timer
  const pct = (100 * stats.coverage).toFixed(1), fr = cur.frame === undefined ? '' : `frame ${String(cur.frame + 1).padStart(3)}/${cur.n} · `;
  const sStar = Number.isNaN(stats.max) ? '—' : stats.max.toFixed(2);
  const msg = [
    'ready',
    `scan 1/2 · ${fr}distance ${d.toFixed(0)} mm · coverage ${pct} % · max A ${sStar}`,
    `π0.5 ← “${FLIP_INSTRUCTION}”`,
    `scan 2/2 · ${fr}distance ${d.toFixed(0)} mm · coverage ${pct} % · max A ${sStar}`,
    `decision · s* = max A = ${sStar} ${stats.max >= tau ? '≥' : '<'} τ = ${tau.toFixed(2)}${decided ? ' → ' + v : ''}`,
    `π0.5 ← “${instruction(v)}”`,
  ][stage];
  $('status').textContent = `step ${stage}/${STAGES.length - 1} · ${msg}${running ? '' : stage ? ' · done' : ''}`;
  const el = t0 === null ? 0 : (performance.now() - t0) / 1000;
  $('timer').textContent = `${Math.floor(el / 60)}:${String(Math.floor(el % 60)).padStart(2, '0')} / 4:00`;
  $('timer').classList.toggle('over', el > BUDGET_S);
}

// ───────────────────────── layout + input ─────────────────────────
function layout() {
  const H = 900, W = Math.max(1500, H * innerWidth / innerHeight);
  const st = $('stage');
  st.style.width = W + 'px'; st.style.transform = `scale(${Math.min(innerHeight / H, innerWidth / W)})`;
  if (!D) return;
  const sc = document.querySelector('.scene'), side = Math.min(sc.clientHeight, sc.clientWidth);
  persp = D.camera.fx * (side / D.camera.height) * zoom;       // the camera's focal length, in scene pixels
  for (const s of document.querySelectorAll('.scene')) s.style.perspective = persp + 'px';
}

function bind() {
  for (const sc of document.querySelectorAll('.scene')) {
    sc.addEventListener('pointerdown', (e) => { dragging = { x: e.clientX, y: e.clientY }; sc.setPointerCapture(e.pointerId); });
    sc.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      U = mul(mul(rotX((e.clientY - dragging.y) * 0.007), rotY(-(e.clientX - dragging.x) * 0.007)), U);
      dragging = { x: e.clientX, y: e.clientY };
    });
    const up = () => { dragging = null; };
    sc.addEventListener('pointerup', up); sc.addEventListener('pointercancel', up);
  }
  for (const g of document.querySelectorAll('.gizmo')) {
    g.addEventListener('pointerdown', (e) => { e.stopPropagation(); U = I3; });
  }
  for (const id of ['instrDefect', 'instrClean']) {
    const el = $(id);
    el.value = localStorage.getItem('robotx.' + id) || DEFAULTS[id];
    el.addEventListener('input', () => localStorage.setItem('robotx.' + id, el.value));
  }
  addEventListener('keydown', (e) => {
    if (e.target.tagName === 'TEXTAREA') { if (e.key === 'Escape') e.target.blur(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === ' ' || k === 'arrowright' || k === 'pagedown') { e.preventDefault(); advance(); }
    else if (k === 'arrowleft' || k === 'pageup') { e.preventDefault(); jump(Math.max(0, stage - 1)); }
    else if (k === 'r') reset();
    else if (k === 'a') { auto = !auto; autoWait = 0; }
    else if (k === 'v') U = I3;
    else if (k === 'f') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); }
  });
  addEventListener('resize', layout);
}

// ───────────────────────── boot ─────────────────────────
bind(); layout();
$('status').textContent = 'loading replay…';
load().then(() => {
  atlasPhoto = mkCanvas(NX, NY); atlasHeat = mkCanvas(NX, NY); atlasHot = mkCanvas(NX, NY);
  const h = mkCanvas(12, 12), c = h.getContext('2d');
  c.fillStyle = '#fff'; c.fillRect(0, 0, 12, 12); c.strokeStyle = '#a8a8a8'; c.lineWidth = 1.5;
  for (const k of [-12, 0, 12]) { c.beginPath(); c.moveTo(k, 12); c.lineTo(k + 12, 0); c.stroke(); }
  hatch = c.createPattern(h, 'repeat');
  buildWorld($('worldTex'), 'tex'); buildWorld($('worldAno'), 'ano');
  layout();
  let last = performance.now();
  const frame = (now) => { tick(Math.min(0.1, (now - last) / 1000)); last = now; render(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
}).catch((err) => { $('status').textContent = 'no replay data in data/replay/ — build it with tools/build_replay.py (see README)'; console.error(err); });
})();
