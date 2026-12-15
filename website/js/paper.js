import { ShotPlayer, prefetch } from './player.js?v=r1214215714';
import { STORY } from './story.js?v=r1214215714';
import { DEFAULTS, loadField, computeTerms, turbo, mapValue } from './field.js?v=r1214215714';
import { asset } from './assets.js?v=r1214215714';
import * as THREE from 'three';
const $ = (s, el = document) => el.querySelector(s);
const MAP_FRAMES = ['e_cone', 'e_span', 'e_clear', 'e_mat', 'e_edge', 'g', 'phys', 'A', 'wrap', 'Q', 'Q_np'];
const LABELS = { 'fa.': 'the faucet lever', 'gs.': 'grasp search on the faucet', 'bd.': 'key poses on the oven', 'hero.': 'the oven: a generated interaction',
  'core.hand': 'the deformable hand on the oven door', 'core.motion': 'the motion prior fills in the motion', 'core.keys': 'stance and key poses on the oven',
  'mp.': 'the motion prior on the oven', 'hs.': 'the deformable hand' };
function math(html) {
  const k = window.katex;
  if (!k) return html;
  html = html.replace(/\\\[([\s\S]*?)\\\]/g, (_, m) => { try { return '<div class="eq">' + k.renderToString(m, { displayMode: true, throwOnError: false }) + '</div>'; } catch { return m; } });
  return html.replace(/\$([^$]+)\$/g, (_, m) => { try { return k.renderToString(m, { throwOnError: false }); } catch { return m; } });
}
const tex = (x) => (x && /\$|\\\[/.test(x) ? math(x) : (x || ''));
const plain = (x) => (x || '').replace(/\$([^$]*)\$/g, (_, m) => m.replace(/\\(?:text|mathrm|mathbf)\{([^{}]*)\}/g, '$1').replace(/[\\{}]/g, '').replace(/\^/g, '').replace(/_/g, ''))
  .replace(/<[^>]+>/g, '').replace(/"/g, '&quot;');
function piece(P, ref) {
  const [id, rest] = ref.split(':');
  const p = P[id];
  if (!p) return `<span class="missing">[${ref}]</span>`;
  if (rest === undefined) return p.html;
  const [range, item] = rest.split('#');
  let [a, b] = range.split('-').map(Number);
  if (Number.isNaN(b) || b === undefined) b = a + 1;
  let s = p.sent.slice(a, b).join(' ');
  if (item) {
    const parts = s.split(/\((?=(?:i|ii|iii|iv|v)\))/);
    if (item === 'head') return parts[0].replace(/[:;\s]+$/, '.');
    const k = { i: 1, ii: 2, iii: 3, iv: 4, v: 5 }[item];
    s = parts[k] ? '(' + parts[k].replace(/;?\s*(and\s*)?$/, '').replace(/[;,]\s*$/, '') + '.' : '';
  }
  return s;
}
async function main() {
  const P = await (await fetch('data/prose.json', { cache: 'no-cache' })).json();
  const HL = await fetch('data/highlights.json', { cache: 'no-cache' }).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
  const hl = (h, id) => {
    for (const ph of HL[id] || []) { const k = h.indexOf(ph); if (k >= 0) h = h.slice(0, k) + '<mark class="hl">' + ph + '</mark>' + h.slice(k + ph.length); }
    return h;
  };
  const text = $('#text'), blocks = [];
  const RUNIN = /^\s*<b class="rp">([^<]*)<\/b>\s*/;
  const norm = (x) => (x || '').toLowerCase().replace(/[^a-z]/g, '');
  const cardEl = (b, num, cls, heading) => {
    const d = document.createElement('div'); d.className = `card blk ${cls}`; d.dataset.i = blocks.length;
    const paras = b.t.map((r) => piece(P, r));
    const m = paras.length && paras[0].match(RUNIN);
    if (m && (b.title || (heading && norm(heading).startsWith(norm(m[1]).replace(/term$/, ''))))) paras[0] = paras[0].replace(RUNIN, '');
    d.innerHTML = `<div class="card-head"><span class="card-num">${num}</span>${b.title ? `<span class="card-title">${tex(b.title)}</span>` : ''}</div>`
      + `<div class="card-body">${paras.map((h, k) => `<p>${math(hl(h, b.t[k].split(':')[0]))}</p>`).join('')}</div>`;
    return d;
  };
  let n = 0;
  const lead = document.createElement('div'); lead.className = 'lead-in';
  lead.innerHTML = '<h1>FullDexArt, step by step</h1><p>The paper&rsquo;s own text, one numbered card per step of the pipeline; the view on the left draws '
    + 'what the card you are reading describes. Under a card, &ldquo;Show the details&rdquo; opens the cards behind it.</p>';
  text.appendChild(lead);
  STORY.forEach((sec, si) => {
    const h = document.createElement('h2'); h.id = `s${si}`; h.innerHTML = `<span class="sec-k">Part ${si + 1}</span>` + sec.h + (sec.sub ? ` <span class="sub">${sec.sub}</span>` : '');
    text.appendChild(h);
    sec.cards.forEach((c) => {
      n += 1; const num = n;
      const d = cardEl(c, num, 'top'); d.id = `c${num}`;
      text.appendChild(d); blocks.push({ ...c, el: d, sec: si, num: String(num), label: c.title });
      if (!c.fold || !c.fold.length) return;
      const fold = document.createElement('div'); fold.className = 'fold'; fold.hidden = true;
      const btn = document.createElement('button'); btn.className = 'fold-btn'; btn.type = 'button';
      const label = (open) => `${open ? '&#9662; Hide' : '&#9656; Show'} the details: ${c.fold.length} card${c.fold.length > 1 ? 's' : ''} (${num}.1${c.fold.length > 1 ? `&ndash;${num}.${c.fold.length}` : ''})`;
      btn.innerHTML = label(false); btn.setAttribute('aria-expanded', 'false');
      btn.addEventListener('click', () => {
        const open = fold.hidden; fold.hidden = !open; btn.innerHTML = label(open); btn.setAttribute('aria-expanded', String(open));
        d.classList.toggle('open', open);
        if (!open && fold.contains(document.querySelector('.blk.on'))) goTo(blocks.findIndex((x) => x.el === d));
        outlineSubs(); track();
      });
      d.appendChild(btn);
      let fh = '';
      c.fold.forEach((f, j) => {
        if (f.h) { fh = f.h; const h4 = document.createElement('h4'); h4.className = 'fold-h'; h4.innerHTML = tex(f.h); fold.appendChild(h4); }
        const e = cardEl(f, `${num}.${j + 1}`, 'sub', f.h); e.id = `c${num}-${j + 1}`;
        fold.appendChild(e); blocks.push({ ...f, el: e, sec: si, num: `${num}.${j + 1}`, parent: num, label: c.title, sublabel: fh, fold, btn });
      });
      text.appendChild(fold);
    });
  });
  const tops = blocks.map((b, i) => [b, i]).filter(([b]) => !b.parent);
  const esc = (x) => x.replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const shortName = (b, first) => {
    if (first && b.h) return b.h;
    const raw = b.t.map((r) => piece(P, r)).join(' ');
    const run = raw.match(/^\s*<b class="rp">([^<]*)<\/b>/);
    if (run && run[1].trim().length > 2) return run[1].trim().replace(/[.:]$/, '');
    let x = raw.replace(/<[^>]+>/g, ' ').replace(/\\\[[\s\S]*?\\\]/g, ' ').replace(/\$[^$]*\$/g, ' ')
      .replace(/&[a-z]+;/g, ' ').replace(/\([^)]{0,40}\d{4}[^)]*\)/g, ' ').replace(/\s+([,.;:])/g, '$1').replace(/\s+/g, ' ').trim();
    const w = x.split(' '); let o = '';
    for (const k of w) { if ((o + ' ' + k).length > 34) break; o = (o ? o + ' ' : '') + k; }
    return o.replace(/[,;:(]+$/, '') + (o.length < x.length ? '…' : '');
  };
  const panel = $('#toc-panel');
  panel.innerHTML = '<div class="tp-head"><span class="tp-h">Contents</span><button id="tp-toggle" class="tp-toggle" type="button" title="collapse the contents to numbers" aria-label="collapse the contents">&#171;</button></div>'
    + '<nav class="tp-list" aria-label="contents">' + STORY.map((sec, si) => `<div class="tp-sec" data-sec="${si}"><a class="tp-name" href="#s${si}">${tex(sec.h)}</a>`
      + tops.filter(([b]) => b.sec === si).map(([b, i]) => `<a class="tp-card" href="#c${b.num}" data-i="${i}" title="${b.num}. ${plain(b.title)}"><span class="n">${b.num}</span><span class="t">${tex(b.title)}</span>`
        + `${b.fold && b.fold.length ? `<span class="x" data-x="${i}" title="show / hide this card's details" role="button" aria-label="details">${b.fold.length}</span>` : ''}</a><div class="tp-subs" data-parent="${b.num}"></div>`).join('')
      + '</div>').join('') + '</nav>';
  const outline = panel;
  function outlineSubs() {
    panel.querySelectorAll('.tp-subs').forEach((el) => {
      const subs = blocks.map((b, i) => [b, i]).filter(([b]) => String(b.parent) === el.dataset.parent && !b.fold.hidden);
      el.innerHTML = subs.map(([b, i]) => `<a class="tp-sub" href="#${b.el.id}" data-i="${i}" title="${b.num}"><span class="n">${b.num}</span><span class="t">${((nm) => (/\$/.test(nm) ? tex(nm) : esc(nm)))(shortName(b, true))}</span></a>`).join('');
      const a = el.previousElementSibling; if (a) a.classList.toggle('open', subs.length > 0);
    });
  }
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch {   } return null; };
  const setRail = (on) => { document.body.classList.toggle('toc-rail', on); const t = $('#tp-toggle'); t.innerHTML = on ? '&#187;' : '&#171;'; t.title = on ? 'show the titles' : 'collapse the contents to numbers'; };
  const pref = store('fda.toc');
  setRail(pref ? pref === 'rail' : innerWidth < 1200);
  $('#tp-toggle').addEventListener('click', () => {
    if (document.body.classList.contains('toc-drawer')) { document.body.classList.remove('toc-drawer'); return; }
    const on = !document.body.classList.contains('toc-rail'); setRail(on); store('fda.toc', on ? 'rail' : 'full'); requestAnimationFrame(track);
  });
  document.addEventListener('click', (e) => {
    if (e.target.closest('#toc-open')) { document.body.classList.toggle('toc-drawer'); return; }
    if (e.target.closest('.tp-backdrop') || (document.body.classList.contains('toc-drawer') && e.target.closest('#toc-panel a'))) document.body.classList.remove('toc-drawer');
  });
  panel.addEventListener('click', (e) => {
    const x = e.target.closest('.x'); if (!x) return;
    e.preventDefault(); e.stopPropagation();
    const c = blocks[Number(x.dataset.x)]; const btn = c.el.querySelector('.fold-btn'); if (btn) btn.click();
  }, true);
  function goTo(i) {
    const b = blocks[i]; if (!b) return;
    if (b.fold && b.fold.hidden) b.btn.click();
    const r = b.el.getBoundingClientRect();
    window.scrollTo({ top: window.scrollY + r.top - lineY() + 8, behavior: 'auto' });
    track();
  }
  document.addEventListener('click', (e) => {
    const a = e.target.closest('a[href^="#c"]'); if (!a) return;
    const i = blocks.findIndex((b) => b.el.id === a.getAttribute('href').slice(1));
    if (i >= 0) { e.preventDefault(); history.replaceState(null, '', a.getAttribute('href')); goTo(i); }
  });
  const stage = $('#stage');
  const holder = document.createElement('div'); holder.className = 'stage-3d'; stage.appendChild(holder);
  const video = document.createElement('video'); Object.assign(video, { muted: true, loop: true, playsInline: true }); video.className = 'stage-video';
  stage.appendChild(video);
  const veil = document.createElement('div'); veil.className = 'stage-veil'; stage.appendChild(veil);
  const chip = document.createElement('div'); chip.className = 'stage-verdict'; chip.hidden = true; stage.appendChild(chip);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let shown = null;
  function head(b) {
    const hd = $('.stage-head'); hd.classList.remove('swap'); void hd.offsetWidth; hd.classList.add('swap');
    $('#stage-num').textContent = b.num;
    $('#stage-title').innerHTML = tex(b.label) + (b.parent ? `<span class="st-sub">${b.sublabel ? tex(b.sublabel) : 'details'}</span>` : '');
    chip.hidden = !b.v; chip.textContent = b.v || '';
  }
  const player = new ShotPlayer(holder, { followButton: false }); player.enableOrbit({ zoom: true });
  if (matchMedia('(pointer: coarse)').matches)
    $('#stage-hint').textContent = 'drag to orbit \u00b7 two fingers to pan \u00b7 pinch to zoom \u00b7 double-tap to reset';
  const bar = $('#stage-progress'), fill = bar.querySelector('.fill'), ticksEl = bar.querySelector('.ticks');
  let seg = null, lastP = -1;
  const pp = $('#playpause'), rp = $('#replay');
  const isPlaying = () => !!seg && (seg.video ? !video.paused && !video.ended : !!player.playing);
  function toggle() {
    if (!seg) return;
    if (seg.video) { if (video.paused) video.play().catch(() => {}); else video.pause(); return; }
    if (player.playing) { player.stop(); return; }
    const t = player.t >= seg.t1 - 0.05 || player.t < seg.t0 ? seg.t0 : player.t;
    player.play(t, seg.t1);
  }
  pp.addEventListener('click', toggle);
  const card = $('.stage-card');
  card.addEventListener('pointerdown', (e) => { if (!e.target.closest('input, button, a')) card.focus({ preventScroll: true }); });
  card.addEventListener('keydown', (e) => { if ((e.key === ' ' || e.code === 'Space') && !e.target.closest('input, button, a')) { e.preventDefault(); toggle(); } });
  let lastPlay = null;
  function setSeg(x) {
    seg = x; lastP = -1; bar.hidden = !x; fill.style.width = '0%'; pp.hidden = !x; rp.hidden = !x; lastPlay = null;
    ticksEl.innerHTML = x && x.ticks ? x.ticks.map((t) => `<i style="left:${(100 * (t - x.t0) / (x.t1 - x.t0)).toFixed(2)}%"></i>`).join('') : '';
  }
  const segP = () => {
    if (!seg) return 0;
    if (seg.video) return video.duration ? video.currentTime / video.duration : 0;
    return Math.max(0, Math.min(1, (player.t - seg.t0) / Math.max(1e-6, seg.t1 - seg.t0)));
  };
  (function tick() {
    if (seg && !document.hidden) {
      const q = Math.round(segP() * 1000) / 10; if (q !== lastP) { lastP = q; fill.style.width = `${q}%`; bar.setAttribute('aria-valuenow', String(Math.round(q))); }
      const pl = isPlaying(); if (pl !== lastPlay) { lastPlay = pl; pp.innerHTML = pl ? '&#10074;&#10074;' : '&#9654;'; pp.title = pl ? 'pause (Space)' : 'play (Space)'; pp.setAttribute('aria-label', pl ? 'pause' : 'play'); }
    }
    requestAnimationFrame(tick);
  }());
  let wasPlaying = false;
  const seekTo = (e, done) => {
    if (!seg) return;
    const r = bar.getBoundingClientRect(); const f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    if (seg.video) {
      if (video.duration) video.currentTime = Math.min(video.duration - 0.05, f * video.duration);
      if (done && wasPlaying) video.play().catch(() => {});
      return;
    }
    const t = seg.t0 + f * (seg.t1 - seg.t0);
    player.stop(); player.seek(t);
    if (done && wasPlaying && t < seg.t1 - 0.05) player.play(t, seg.t1);
  };
  bar.addEventListener('pointerdown', (e) => { wasPlaying = isPlaying(); if (seg && seg.video) video.pause(); bar.setPointerCapture(e.pointerId); bar.classList.add('drag'); seekTo(e, false); });
  bar.addEventListener('pointermove', (e) => { if (bar.classList.contains('drag')) seekTo(e, false); });
  const endDrag = (e) => { if (!bar.classList.contains('drag')) return; bar.classList.remove('drag'); seekTo(e, true); };
  bar.addEventListener('pointerup', endDrag); bar.addEventListener('pointercancel', () => bar.classList.remove('drag'));
  let cur = -1, beatT = 0, loads = 0;
  async function ensure(sid) {
    if (player.shot === sid) return true;
    const my = ++loads; stage.classList.add('loading');
    try { return !!(await player.load(`shots/${sid}`)) && player.shot === sid; }
    catch (e) { console.error(e); return false; }
    finally { if (my === loads) stage.classList.remove('loading'); }
  }
  let fetching = Promise.resolve();
  function prefetchAfter(i) {
    const want = [];
    for (let k = i + 1; k < blocks.length && want.length < 2; k++) {
      const s = blocks[k].s[0].replace(/^@/, '');
      if (!['video', 'img'].includes(s) && s !== player.shot && !want.includes(s)) want.push(s);
    }
    for (const s of want) fetching = fetching.then(() => prefetch(`shots/${s}`)).catch(() => {});
  }
  const beatsOf = () => player.beats || [];
  async function show(i, replay = false) {
    const b = blocks[i]; const [kind, arg] = b.s;
    $('#follow').hidden = true; player.follow();
    clearLive();
    head(b);
    const key = kind === 'img' || kind === 'video' ? `${kind}:${arg}` : kind.replace(/^@/, '');
    const change = shown !== null && key !== shown;
    if (change) { veil.classList.add('on'); await sleep(140); if (cur !== i) return; }
    const reveal = () => { shown = key; requestAnimationFrame(() => veil.classList.remove('on')); };
    $('#stage-hint').hidden = kind === 'img' || kind === 'video';
    setSeg(null);
    if (kind === 'img') {
      holder.style.display = 'none'; video.pause(); video.style.display = 'block';
      video.removeAttribute('src'); video.load(); video.poster = arg;
      $('#stage-label').textContent = 'a figure from the paper';
      reveal();
      return;
    }
    if (kind === 'video') {
      holder.style.display = 'none'; video.style.display = 'block';
      if (!video.src.endsWith(`media/${arg}.mp4`)) { video.src = asset(`media/${arg}.mp4`); video.poster = `media/${arg}.jpg`; }
      video.currentTime = 0; video.play().catch(() => {});
      $('#stage-label').textContent = 'recorded clip from the narrated video';
      setSeg({ video: true });
      reveal();
      return;
    }
    video.pause(); video.style.display = 'none'; holder.style.display = 'block';
    const sid = kind.replace(/^@/, '');
    if (!(await ensure(sid)) || cur !== i) { if (cur === i) reveal(); return; }
    reveal();
    prefetchAfter(i);
    $('#stage-label').textContent = Object.entries(LABELS).find(([k]) => sid.startsWith(k))?.[1] || '';
    if (kind.startsWith('@')) { player.stop(); player.seek(arg / player.fps); beatT = arg / player.fps; }
    else if (arg === '*') {
      const t1 = player.duration - 1 / player.fps;
      const from = !replay && Math.abs(beatT - t1) < 0.05 && player.t > 0 && player.t < t1 ? player.t : 0;
      setSeg({ t0: 0, t1, ticks: beatsOf().map((x) => x[1]).filter((t) => t > 0.05 && t < t1 - 0.05) });
      beatT = t1; player.play(from, t1);
    } else {
      const bs = beatsOf(); const k = bs.findIndex((x) => x[0] === arg);
      const kw = k >= 0 && k + 1 < bs.length && bs[k + 1][0] === `${arg} worse` ? k + 1 : k;
      const t1 = kw >= 0 ? bs[kw][1] - 1 / player.fps : player.duration;
      let k0 = k - 1; if (k0 >= 0 && bs[k0][0] === `${arg} bad`) k0 -= 1;
      const t0 = k0 >= 0 ? bs[k0][1] : 0;
      const from = !replay && player.t > t0 && player.t < t1 && Math.abs(beatT - t0) < 0.05 ? player.t : t0;
      setSeg({ t0, t1, ticks: bs.map((x) => x[1]).filter((t) => t > t0 + 0.05 && t < t1 - 0.05) });
      beatT = t1;
      player.play(from, t1);
    }
    if (b.live) setLive(b.live, sid);
  }
  $('#replay').addEventListener('click', () => { if (cur >= 0) show(cur, true); });
  $('#follow').addEventListener('click', () => { player.follow(); $('#follow').hidden = true; });
  holder.addEventListener('sp-free', () => { $('#follow').hidden = false; });
  holder.addEventListener('sp-follow', () => { $('#follow').hidden = true; });
  document.addEventListener('keydown', (e) => {
    if ((e.key === 'p' || e.key === 'P') && !/input|textarea/i.test(e.target.tagName)) player.togglePerf();
  });
  const live = $('#live'); let liveMesh = null, field = null;
  function clearLive() { live.hidden = true; live.innerHTML = ''; if (liveMesh) { liveMesh.parent?.remove(liveMesh); liveMesh = null; player.setHidden(null); } }
  async function fieldMesh() {
    if (!field) field = await loadField('data/faucet');
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(field.V, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(field.N, 3));
    g.setIndex(new THREE.BufferAttribute(field.F, 1));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(field.n * 3), 3));
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.5, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
    m.castShadow = true; m.receiveShadow = true;
    m.position.set(...field.meta.origin);
    m.updateMatrix(); m.matrixAutoUpdate = false;
    return m;
  }
  function paint(mesh, P, name) {
    const T = computeTerms(field, P), c = mesh.geometry.attributes.color.array;
    for (let i = 0; i < field.n; i++) {
      const v = mapValue(name, T, field, i); const col = v === null ? [0.75, 0.75, 0.78] : turbo(v);
      for (let k = 0; k < 3; k++) c[3 * i + k] = Math.pow(col[k], 2.2);
    }
    mesh.geometry.attributes.color.needsUpdate = true; player._draw();
    return T;
  }
  async function setLive(kind, sid) {
    live.hidden = false;
    if (kind === 'mu') {
      live.innerHTML = `<label>friction coefficient <b>μ</b><input type="range" min="0.3" max="1.5" step="0.01" value="${DEFAULTS.mu}"><output></output></label>
        <p>Drag: the colours on the lever re-score each point's <i>e</i><sub>cone</sub> with your μ. A larger μ is a wider cone (half-angle φ = arctan μ, in the readout), so fewer chords tilt past it. The cones drawn in the scene stay at the paper's μ.</p>`;
      liveMesh = await fieldMesh(); player.scene.add(liveMesh); player.setHidden(/^lever/);
      const inp = live.querySelector('input'), out = live.querySelector('output'), P = { ...DEFAULTS };
      const upd = () => { P.mu = Number(inp.value); out.textContent = `${P.mu.toFixed(2)} (φ = ${(Math.atan(P.mu) * 180 / Math.PI).toFixed(0)}°)`; paint(liveMesh, P, 'e_cone'); };
      inp.addEventListener('input', upd); upd();
    } else if (kind === 'compose') {
      const F = [['w_g', 'g', 'geometry'], ['w_phys', 'Φ', 'physics'], ['w_A', 'A', 'pad support'], ['w_omega', 'ω', 'wrap']];
      live.innerHTML = `<div class="toggles">${F.map(([k, s, n]) => `<label><input type="checkbox" data-k="${k}" checked> <b>${s}</b> ${n}</label>`).join('')}</div>
        <p>Untick a factor: the field is recomputed without it and its best region moves (blue = the best chords).</p>`;
      liveMesh = await fieldMesh(); player.scene.add(liveMesh); player.setHidden(/^lever/);
      const P = { ...DEFAULTS };
      const upd = () => { live.querySelectorAll('input').forEach((x) => { P[x.dataset.k] = x.checked ? 1 : 0; }); paint(liveMesh, P, 'Q'); };
      live.addEventListener('change', upd); upd();
    } else if (kind === 'roll') {
      live.innerHTML = `<label>roll about the chord<input type="range" min="0" max="11" step="1" value="8"><output></output></label>
        <p>Turn the grasp about its chord: the dial shows the wrist comfort cost of each orientation for a person standing in front of the sink.</p>`;
      const inp = live.querySelector('input'), out = live.querySelector('output');
      const upd = () => { const k = Number(inp.value); out.textContent = `${30 * k}°`; player.stop(); player.seek(0.9 + 0.76 * k + 0.25); };
      inp.addEventListener('input', upd);
    }
  }
  const narrow = () => matchMedia('(max-width: 1100px)').matches;
  function lineY() {
    if (narrow()) { const r = $('.stage-col').getBoundingClientRect(); return Math.min(innerHeight * 0.78, r.bottom + 56); }
    return Math.round(innerHeight * 0.36);
  }
  let showTimer = null, raf = 0;
  function setActive(i) {
    if (i === cur) return;
    cur = i;
    const b = blocks[i];
    blocks.forEach((x, k) => x.el.classList.toggle('on', k === i));
    document.body.classList.add('reading');
    const topI = b.parent ? blocks.findIndex((x) => x.num === String(b.parent)) : i;
    panel.querySelectorAll('.tp-card').forEach((a) => { const k = Number(a.dataset.i); a.classList.toggle('on', k === topI); a.classList.toggle('here', k === i); a.classList.toggle('done', k < topI); });
    panel.querySelectorAll('.tp-sub').forEach((a) => { const k = Number(a.dataset.i); a.classList.toggle('on', k === i); a.classList.toggle('done', k < i); });
    panel.querySelectorAll('.tp-sec').forEach((el) => { const k = Number(el.dataset.sec); el.classList.toggle('on', k === b.sec); });
    const on = panel.querySelector('.tp-sub.on') || panel.querySelector('.tp-card.on');
    const list = panel.querySelector('.tp-list');
    if (on && list.scrollHeight > list.clientHeight) {
      const r = on.getBoundingClientRect(), R = list.getBoundingClientRect();
      if (r.top < R.top + 30 || r.bottom > R.bottom - 30) list.scrollTo({ top: list.scrollTop + r.top - R.top - list.clientHeight / 2, behavior: 'smooth' });
    }
    clearTimeout(showTimer); showTimer = setTimeout(() => { if (cur === i) show(i); }, 160);
  }
  function track() {
    raf = 0;
    const y = lineY();
    let best = -1, first = -1;
    for (let k = 0; k < blocks.length; k++) {
      const el = blocks[k].el; if (el.offsetParent === null) continue;
      if (first < 0) first = k;
      if (el.getBoundingClientRect().top <= y + 1) best = k; else if (best >= 0) break;
    }
    setActive(best >= 0 ? best : first);
  }
  const onScroll = () => { if (!raf) raf = requestAnimationFrame(track); };
  addEventListener('scroll', onScroll, { passive: true }); addEventListener('resize', onScroll);
  text.addEventListener('click', (e) => {
    if (e.target.closest('a, button, input')) return;
    const c = e.target.closest('.card'); if (!c || c.classList.contains('on')) return;
    goTo(Number(c.dataset.i));
  });
  outlineSubs(); track();
  const deep = () => (location.hash.startsWith('#c') ? blocks.findIndex((b) => b.el.id === location.hash.slice(1)) : -1);
  { const i = deep();
    if (i >= 0) {
      let moved = false; const stop = () => { moved = true; };
      for (const ev_ of ['wheel', 'touchstart', 'keydown', 'mousedown']) addEventListener(ev_, stop, { passive: true, once: true });
      goTo(i);
      for (const t of [120, 350, 800, 1500, 2500]) setTimeout(() => { if (!moved) goTo(i); }, t);
      if (document.fonts) document.fonts.ready.then(() => { if (!moved) goTo(i); });
    } }
  addEventListener('hashchange', () => { const i = deep(); if (i >= 0) goTo(i); });
  window.PAPER = { player, blocks, show, goTo, lineY, get cur() { return cur; }, get seg() { return seg; }, progress: segP, isPlaying, toggle };
  document.body.classList.add('ready');
}
main().catch((e) => { console.error(e); window.__errs = String(e); document.body.classList.add('ready'); });
