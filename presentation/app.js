/* RobotX presentation — inspect-and-sort visuals.
 *
 * No dependencies, no build step. Everything shown is driven through the small
 * `Inspect` data API at the bottom of the "maps" section (setTexture / reveal /
 * setScore), so the simulator below can later be replaced by the real pipeline.
 */
(() => {
'use strict';

// ───────────────────────── constants ─────────────────────────
const G = 16;                       // anomaly / reveal grid per face (G×G cells)
const TEX = 256;                    // face canvas resolution
const CS = TEX / G;                 // cell size in px
const TAU = 0.5;                    // decision threshold on the anomaly score
const FACES = ['front', 'right', 'back', 'left', 'top', 'bottom'];   // F1…F6
const BUDGET_S = 240;               // 4-minute talk
const STAGES = ['idle', 'scan1', 'flip', 'scan2', 'decide', 'place'];
const DURATION = [0, 9, 2.6, 3.5, 1.6, 3.5];      // seconds per stage (simulation)
const FLIP_INSTRUCTION = 'Flip the cube upside down.';
const DEFAULTS = {
  instrDefect: 'Put the defective block in the left bin.',
  instrClean: 'Put the clean block in the right bin.',
};

const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = (p) => p * p * (3 - 2 * p);

// ───────────────────────── maps (data model + API) ─────────────────────────
const tex = {}, seen = {}, score = {}, dirty = {};
function resetMaps() {
  for (const f of FACES) {
    seen[f] = new Uint8Array(G * G);
    score[f] = new Float32Array(G * G).fill(NaN);
    dirty[f] = true;
  }
}
const Inspect = {
  FACES, G, TAU,
  reset: resetMaps,
  /** Source image (canvas / img / video) for a face; drawn in grayscale. */
  setTexture(f, img) { tex[f] = img; dirty[f] = true; },
  /** Mark cell i (row-major, 0…G²−1) of face f as observed by the camera. */
  reveal(f, i) { if (!seen[f][i]) { seen[f][i] = 1; dirty[f] = true; } },
  /** Anomaly score in [0,1] for cell i of face f. */
  setScore(f, i, s) { if (score[f][i] !== s) { score[f][i] = s; dirty[f] = true; } },
};
window.Inspect = Inspect;

// ───────────────────────── cube views ─────────────────────────
const hatch = document.createElement('canvas');
hatch.width = hatch.height = TEX;
{
  const c = hatch.getContext('2d');
  c.fillStyle = '#fff'; c.fillRect(0, 0, TEX, TEX);
  c.strokeStyle = '#9a9a9a'; c.lineWidth = 1;
  for (let k = -TEX; k < TEX; k += 8) { c.beginPath(); c.moveTo(k, TEX); c.lineTo(k + TEX, 0); c.stroke(); }
}

const views = { tex: {}, ano: {} };     // kind → face → 2d context
const worlds = [];
function buildWorld(el, kind) {
  el.innerHTML = '<div class="table"></div><div class="orbit"></div><div class="cube"></div><div class="cam"></div>';
  const cube = el.querySelector('.cube');
  for (const f of FACES) {
    const cv = document.createElement('canvas');
    cv.width = cv.height = TEX; cv.className = 'face f-' + f;
    cube.appendChild(cv);
    views[kind][f] = cv.getContext('2d');
  }
  worlds.push({ el, cube, cam: el.querySelector('.cam') });
}

function drawFace(kind, f) {
  const c = views[kind][f];
  c.fillStyle = '#fff'; c.fillRect(0, 0, TEX, TEX);
  for (let i = 0; i < G * G; i++) {
    const x = (i % G) * CS, y = Math.floor(i / G) * CS;
    if (!seen[f][i]) { c.drawImage(hatch, x, y, CS, CS, x, y, CS, CS); continue; }
    if (kind === 'tex') {
      if (tex[f]) {
        const sw = (tex[f].videoWidth || tex[f].width) / G, sh = (tex[f].videoHeight || tex[f].height) / G;
        c.filter = 'grayscale(1)';
        c.drawImage(tex[f], (i % G) * sw, Math.floor(i / G) * sh, sw, sh, x, y, CS, CS);
        c.filter = 'none';
      }
    } else {
      const s = score[f][i];
      if (Number.isNaN(s)) { c.fillStyle = '#d9d9d9'; c.fillRect(x, y, CS, CS); continue; }
      c.fillStyle = '#000';
      c.beginPath(); c.arc(x + CS / 2, y + CS / 2, CS * 0.6 * Math.sqrt(clamp(s, 0, 1)), 0, 6.2832); c.fill();
      if (s >= TAU) { c.lineWidth = 2; c.strokeStyle = '#000'; c.strokeRect(x + 1, y + 1, CS - 2, CS - 2); }
    }
  }
  c.lineWidth = 3; c.strokeStyle = '#000'; c.strokeRect(1.5, 1.5, TEX - 3, TEX - 3);
}

// unfolded nets:      [top]
//               [left][front][right][back]
//                     [bottom]
const NET_POS = { top: [1, 0], left: [0, 1], front: [1, 1], right: [2, 1], back: [3, 1], bottom: [1, 2] };
function drawNet(cv, kind) {
  const c = cv.getContext('2d'), n = cv.width / 4;
  c.clearRect(0, 0, cv.width, cv.height);
  FACES.forEach((f, k) => {
    const [gx, gy] = NET_POS[f];
    c.drawImage(views[kind][f].canvas, gx * n, gy * n, n, n);
    c.font = 'italic 22px LM, serif'; c.fillStyle = '#000';
    const lx = gx * n + (f === 'top' || f === 'bottom' ? n + 8 : 6), ly = gy * n + (f === 'top' || f === 'bottom' ? 26 : -8);
    c.fillText('F', lx, ly); c.font = '15px LM, serif'; c.fillText(String(k + 1), lx + 13, ly + 5);
  });
}

// ───────────────────────── statistics + decision ─────────────────────────
const rows = {};
function buildTable() {
  const tb = document.querySelector('#stats tbody');
  FACES.forEach((f, k) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><i>F</i><sub>${k + 1}</sub> <span style="color:#666;font-size:.85em">${f}</span></td><td>—</td><td>—</td><td>—</td>`;
    tb.appendChild(tr); rows[f] = tr;
  });
  $('tau').textContent = TAU.toFixed(2);
}
let stats = { max: NaN, argmax: null, coverage: 0 };
function updateStats() {
  let totSeen = 0, totN = 0, totSum = 0, gMax = NaN, arg = null;
  for (const f of FACES) {
    let n = 0, sum = 0, mx = NaN, sn = 0;
    for (let i = 0; i < G * G; i++) {
      sn += seen[f][i];
      const s = score[f][i];
      if (!Number.isNaN(s)) { n++; sum += s; if (!(mx >= s)) mx = s; }
    }
    const td = rows[f].children;
    td[1].textContent = (100 * sn / (G * G)).toFixed(0) + ' %';
    td[2].textContent = n ? (sum / n).toFixed(2) : '—';
    td[3].textContent = n ? mx.toFixed(2) : '—';
    totSeen += sn; totN += n; totSum += sum;
    if (n && !(gMax >= mx)) { gMax = mx; arg = f; }
  }
  stats = { max: gMax, argmax: arg, coverage: totSeen / (6 * G * G) };
  $('totCov').textContent = (100 * stats.coverage).toFixed(1) + ' %';
  $('totMean').textContent = totN ? (totSum / totN).toFixed(2) : '—';
  $('totMax').textContent = totN ? gMax.toFixed(2) : '—';
  $('sStar').textContent = totN ? gMax.toFixed(2) : '—';
  $('cmp').textContent = totN ? (gMax >= TAU ? '≥' : '<') : '';
}
const verdict = () => (stats.max >= TAU ? 'defect' : 'clean');
const instruction = (v) => $(v === 'defect' ? 'instrDefect' : 'instrClean').value.trim();
/** The sentence decides the bin: look for left/right in it, else defect→left, clean→right. */
function binFor(v) {
  const t = instruction(v).toLowerCase();
  const l = /\b(left|gauche)\b/.test(t), r = /\b(right|droite)\b/.test(t);
  if (l !== r) return l ? 'left' : 'right';
  return v === 'defect' ? 'left' : 'right';
}

// ───────────────────────── simulator (stand-in for the real pipeline) ─────────────────────────
function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

const SAMPLES = {
  1: { name: '1 (defect on hidden face)', defects: { bottom: ['stain', 'scratch'] } },
  2: { name: '2 (defect on side face)', defects: { right: ['scratch'] } },
  3: { name: '3 (clean)', defects: {} },
};
let truth = {};       // face → Float32Array of simulated anomaly scores
function buildSample(id) {
  const R = rng(1000 + id * 77);
  FACES.forEach((f, k) => {
    const cv = document.createElement('canvas'); cv.width = cv.height = TEX;
    const c = cv.getContext('2d');
    const mk = document.createElement('canvas'); mk.width = mk.height = TEX;
    const m = mk.getContext('2d');
    // moulded-plastic look: flat grey, grain, bevel, stencilled face number, fiducials
    c.fillStyle = '#cdcdcd'; c.fillRect(0, 0, TEX, TEX);
    const im = c.getImageData(0, 0, TEX, TEX);
    for (let p = 0; p < im.data.length; p += 4) { const d = (R() - 0.5) * 22; im.data[p] += d; im.data[p + 1] += d; im.data[p + 2] += d; }
    c.putImageData(im, 0, 0);
    c.lineWidth = 10; c.strokeStyle = 'rgba(0,0,0,.18)'; c.strokeRect(5, 5, TEX - 10, TEX - 10);
    c.fillStyle = 'rgba(0,0,0,.72)'; c.font = 'bold 120px Consolas, monospace'; c.textAlign = 'center'; c.textBaseline = 'middle';
    c.fillText(String(k + 1), TEX / 2, TEX / 2 + 6);
    c.strokeStyle = 'rgba(0,0,0,.7)'; c.lineWidth = 2;
    for (const [x, y] of [[28, 28], [TEX - 28, 28], [28, TEX - 28], [TEX - 28, TEX - 28]]) {
      c.beginPath(); c.moveTo(x - 9, y); c.lineTo(x + 9, y); c.moveTo(x, y - 9); c.lineTo(x, y + 9); c.stroke();
    }
    for (const kind of (SAMPLES[id].defects[f] || [])) {
      for (const [ctx, col] of [[c, 'rgba(10,10,10,.85)'], [m, '#fff']]) {
        const r2 = rng(id * 31 + k * 7 + kind.length);       // same shape on texture and mask
        ctx.fillStyle = ctx.strokeStyle = col;
        if (kind === 'scratch') {
          ctx.lineWidth = 5; ctx.lineCap = 'round'; ctx.beginPath();
          let x = 40 + r2() * 30, y = 60 + r2() * 40; ctx.moveTo(x, y);
          for (let s = 0; s < 6; s++) { x += 22 + r2() * 14; y += (r2() - 0.3) * 34; ctx.lineTo(x, y); }
          ctx.stroke();
        } else {
          const cx = 150 + r2() * 40, cy = 170 + r2() * 30;
          for (let b = 0; b < 14; b++) { ctx.beginPath(); ctx.arc(cx + (r2() - 0.5) * 50, cy + (r2() - 0.5) * 40, 8 + r2() * 14, 0, 6.2832); ctx.fill(); }
        }
      }
    }
    Inspect.setTexture(f, cv);
    // simulated anomaly scores: background noise + response where the defect mask is
    const md = m.getImageData(0, 0, TEX, TEX).data, raw = new Float32Array(G * G);
    for (let i = 0; i < G * G; i++) {
      let a = 0; const x0 = (i % G) * CS, y0 = Math.floor(i / G) * CS;
      for (let y = y0; y < y0 + CS; y++) for (let x = x0; x < x0 + CS; x++) a += md[(y * TEX + x) * 4 + 3];
      a /= CS * CS * 255;
      raw[i] = 0.04 + 0.13 * R() + (a > 0.01 ? 0.4 + 0.55 * Math.min(1, a * 2.5) : 0);
    }
    const out = new Float32Array(G * G);                    // light blur: detectors respond around a defect too
    for (let i = 0; i < G * G; i++) {
      const cx = i % G, cy = Math.floor(i / G); let acc = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const x = cx + dx, y = cy + dy; if (x < 0 || y < 0 || x >= G || y >= G) continue; acc += raw[y * G + x]; n++;
      }
      out[i] = clamp(0.7 * raw[i] + 0.3 * acc / n, 0, 0.99);
    }
    truth[f] = out;
  });
  $('sampleName').textContent = SAMPLES[id].name;
}

// reveal order o ∈ (0,1] of every cell within its scan
const order1 = {}, order2 = new Float32Array(G * G);
FACES.slice(0, 4).forEach((f, k) => {           // side faces: the sweep travels column by column around the cube
  order1[f] = new Float32Array(G * G);
  for (let i = 0; i < G * G; i++) order1[f][i] = (k * 90 + 90 * ((i % G) + 1) / G) / 360;
});
order1.top = new Float32Array(G * G);           // top face: radial sweep following the camera azimuth
for (let i = 0; i < G * G; i++) {
  const x = (i % G) + 0.5 - G / 2, z = Math.floor(i / G) + 0.5 - G / 2;
  order1.top[i] = Math.max(0.004, (((Math.atan2(x, z) * 180 / Math.PI + 45) % 360 + 360) % 360) / 360);
}
for (let i = 0; i < G * G; i++) {               // hidden face: serpentine raster, no rotation
  const r = Math.floor(i / G), c = i % G;
  order2[i] = (r * G + (r % 2 ? G - 1 - c : c) + 1) / (G * G);
}
const LAG = 0.07;                               // inference trails acquisition
function simScan(f, order, p) {
  const pe = p * (1 + LAG);
  for (let i = 0; i < G * G; i++) {
    if (order[i] <= pe) Inspect.reveal(f, i);
    if (order[i] <= pe - LAG) Inspect.setScore(f, i, truth[f][i]);
  }
}
function simApply(stage, p) {
  if (stage === 1) for (const f in order1) simScan(f, order1[f], p);
  if (stage === 3) simScan('bottom', order2, p);
}

// ───────────────────────── sequencing ─────────────────────────
let stage = 0, prog = 1, running = false, auto = false, autoWait = 0;
let sample = 1, t0 = null;
let yaw = -32, pitch = -26, follow = true, dragging = null;

function start(k) { stage = k; prog = 0; running = true; if (t0 === null) t0 = performance.now(); }
function advance() {
  if (running) { prog = 1; simApply(stage, 1); running = false; return; }
  if (stage < STAGES.length - 1) start(stage + 1);
}
function jump(k) {
  resetMaps();
  for (let s = 1; s <= k; s++) simApply(s, 1);
  stage = k; prog = 1; running = false;
}
function reset() { jump(0); t0 = null; auto = false; yaw = -32; pitch = -26; follow = true; }

function tick(dt) {
  if (running) {
    prog = Math.min(1, prog + dt / DURATION[stage]);
    simApply(stage, prog);
    if (prog >= 1) { running = false; autoWait = 0.7; }
  } else if (auto && stage < STAGES.length - 1) {
    autoWait -= dt; if (autoWait <= 0) start(stage + 1);
  }
  if (follow && !dragging && stage === 1 && running) {
    const target = -(-45 + 360 * prog) - 28;
    yaw += (target - yaw) * Math.min(1, dt * 3);
  }
  if (follow && !dragging && (stage === 2 || stage === 3)) pitch += (-38 - pitch) * Math.min(1, dt * 2);
}

// ───────────────────────── rendering ─────────────────────────
let S = 260;
function render() {
  let any = false;
  for (const f of FACES) if (dirty[f]) { drawFace('tex', f); drawFace('ano', f); dirty[f] = false; any = true; }
  if (any) { drawNet($('netTex'), 'tex'); drawNet($('netAno'), 'ano'); updateStats(); }

  // cube pose: flipped about the left–right axis during stage 2, stays flipped afterwards
  const fp = stage > 2 ? 1 : stage === 2 ? ease(prog) : 0;
  const lift = stage === 2 ? Math.sin(Math.PI * prog) * S * 0.45 : 0;
  const theta = -45 + 360 * prog, R = S * 1.05, camY = -S * 0.8;
  const bill = `rotateY(${-yaw}deg) rotateX(${-pitch}deg)`;
  for (const w of worlds) {
    w.el.style.transform = `rotateX(${pitch}deg) rotateY(${yaw}deg)`;
    w.cube.style.transform = `translateY(${-lift}px) rotateX(${180 * fp}deg)`;
    w.el.classList.toggle('scanning', stage === 1 && running);
    w.el.classList.toggle('scanning2', stage === 3 && running);
    w.cam.style.transform = stage === 3
      ? `translateY(${-R * 1.15}px) ${bill}`
      : `translateY(${camY}px) rotateY(${theta}deg) translateZ(${R}px) rotateY(${-theta}deg) ${bill}`;
  }

  // algorithm listing
  document.querySelectorAll('#algo li').forEach((li) => {
    const k = +li.dataset.stage;
    li.classList.toggle('active', k === stage && (running || stage === 0 || stage === STAGES.length - 1));
    li.classList.toggle('done', k < stage || (k === stage && !running));
  });

  // decision
  const decided = stage > 4 || (stage === 4 && !running);
  const v = verdict();
  const vEl = $('verdict');
  vEl.className = 'verdict' + (decided ? ' ' + v : '');
  vEl.textContent = decided ? v : stage === 4 ? 'evaluating' : 'pending';
  $('chosen').textContent = decided ? `“${instruction(v)}”` : '—';
  $('instrDefect').parentElement.classList.toggle('picked', decided && v === 'defect');
  $('instrClean').parentElement.classList.toggle('picked', decided && v === 'clean');
  FACES.forEach((f, k) => {
    rows[f].classList.toggle('eval', stage === 4 && running && Math.floor(prog * 6) === k);
    rows[f].classList.toggle('argmax', decided && v === 'defect' && stats.argmax === f);
  });

  // workcell
  const side = binFor(v), pp = stage === 5 ? ease(prog) : 0;
  const tx = side === 'left' ? 75 : 325;
  const cx = 200 + (tx - 200) * pp, cy = 65 - Math.sin(Math.PI * pp) * 22;
  const bx = 200, by = 172, L = 105;
  const d = Math.min(Math.hypot(cx - bx, cy - by), 2 * L - 1), a = Math.atan2(cy - by, cx - bx);
  const phi = Math.acos(d / (2 * L)) * (cx < bx ? 1 : -1);
  const ex = bx + L * Math.cos(a + phi), ey = by + L * Math.sin(a + phi);
  $('arm').setAttribute('points', `${bx},${by} ${ex},${ey} ${cx},${cy}`);
  $('elbow').setAttribute('cx', ex); $('elbow').setAttribute('cy', ey);
  const cc = $('cellCube');
  cc.setAttribute('x', cx - 9); cc.setAttribute('y', cy - 9);
  cc.classList.toggle('defect', decided && v === 'defect');
  $('binL').classList.toggle('target', decided && side === 'left');
  $('binR').classList.toggle('target', decided && side === 'right');

  // status line + timer
  const pct = (100 * stats.coverage).toFixed(1);
  const msg = [
    'ready — cube on pad',
    `scan 1/2 · camera azimuth ${String(Math.round(theta + 45)).padStart(3)}° · coverage ${pct} %`,
    `π0.5 ← “${FLIP_INSTRUCTION}”`,
    `scan 2/2 · hidden face only · coverage ${pct} %`,
    `decision · s* = ${Number.isNaN(stats.max) ? '—' : stats.max.toFixed(2)} vs τ = ${TAU.toFixed(2)}`,
    `π0.5 ← “${instruction(v)}”`,
  ][stage];
  $('status').textContent = `step ${stage}/${STAGES.length - 1} · ${msg}${running ? '' : stage ? ' · done' : ''}`;
  const el = t0 === null ? 0 : (performance.now() - t0) / 1000;
  $('timer').textContent = `${Math.floor(el / 60)}:${String(Math.floor(el % 60)).padStart(2, '0')} / 4:00`;
  $('timer').classList.toggle('over', el > BUDGET_S);
  $('flags').textContent = [auto ? 'auto-run' : '', follow ? 'view follows scan' : 'free view'].filter(Boolean).join(' · ');
}

// ───────────────────────── layout + input ─────────────────────────
function layout() {
  const H = 900, W = Math.max(1500, H * innerWidth / innerHeight);
  const k = Math.min(innerHeight / H, innerWidth / W);
  const st = $('stage');
  st.style.width = W + 'px'; st.style.transform = `scale(${k})`;
  S = clamp($('cubes').clientWidth / 2 / 1.85, 150, 212);
  st.style.setProperty('--s', S + 'px');
}

function bind() {
  for (const sc of document.querySelectorAll('.scene')) {
    sc.addEventListener('pointerdown', (e) => { dragging = { x: e.clientX, y: e.clientY }; follow = false; sc.setPointerCapture(e.pointerId); });
    sc.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      yaw += (e.clientX - dragging.x) * 0.4; pitch = clamp(pitch - (e.clientY - dragging.y) * 0.4, -89, 89);
      dragging = { x: e.clientX, y: e.clientY };
    });
    const up = () => { dragging = null; };
    sc.addEventListener('pointerup', up); sc.addEventListener('pointercancel', up);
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
    else if (k === 'arrowleft' || k === 'pageup') { e.preventDefault(); jump(Math.max(0, running ? stage - 1 : stage - 1)); }
    else if (k === 'r') reset();
    else if (k === 'a') { auto = !auto; autoWait = 0; }
    else if (k === 'v') follow = !follow;
    else if (k === 'f') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); }
    else if (k === '1' || k === '2' || k === '3') { sample = +k; buildSample(sample); reset(); }
  });
  addEventListener('resize', layout);
}

// ───────────────────────── boot ─────────────────────────
buildWorld($('worldTex'), 'tex');
buildWorld($('worldAno'), 'ano');
buildTable();
resetMaps();
buildSample(sample);
bind();
layout();
let last = performance.now();
function frame(now) {
  tick(Math.min(0.1, (now - last) / 1000)); last = now;
  render();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
if (document.fonts) document.fonts.ready.then(() => { for (const f of FACES) dirty[f] = true; });
})();
