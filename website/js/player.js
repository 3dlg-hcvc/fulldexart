import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { grabPan, stopGlide } from './orbit_pan.js?v=r1214211418';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Overlay } from './overlay_rt.js?v=r1214211418';
import { bytes } from './bytes.js?v=r1214211418';
const W0 = 1920, H0 = 1080;
const s2l = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const LUT = new Float32Array(256).map((_, i) => s2l(i / 255));
const TYPES = { f32: Float32Array, u32: Uint32Array, u16: Uint16Array, i16: Int16Array, u8: Uint8Array, i8: Int8Array };
const view = (buf, L) => new TYPES[L.dtype](buf, L.offset, L.count);
const PERF = /[?&]perf\b/.test(location.search);
const JSONS = new Map();
function json(url) {
  if (!JSONS.has(url)) { const p = fetch(url, { cache: 'no-cache' }).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }); p.catch(() => JSONS.delete(url)); JSONS.set(url, p); }
  return JSONS.get(url);
}
const rootOf = (base) => base.replace(/shots\/[^/]+\/?$/, '');
const binOf = (base, meta) => `${base}/${meta.gz ? 'shot.bin.gz' : 'shot.bin'}`;
const ROOMS = new Map();
function roomData(root, key) {
  if (!ROOMS.has(key)) {
    const p = (async () => {
      const meta = await json(`${root}rooms/${key}.json`);
      const buf = await bytes(`${root}rooms/${key}.bin.gz`);
      const L = meta.layout, geo = {};
      for (const [kind, g] of Object.entries(meta.groups)) {
        geo[kind] = {
          pos: new THREE.BufferAttribute(new Float32Array(view(buf, L[g.V])), 3),
          nrm: new THREE.BufferAttribute(new Int8Array(view(buf, L[g.N])), 3, true),
          idx: new Uint32Array(view(buf, L[g.F])), piece: g.piece ? new Uint32Array(view(buf, L[g.piece])) : null,
        };
      }
      return { meta, geo };
    })();
    p.catch(() => ROOMS.delete(key));
    ROOMS.set(key, p);
  }
  return ROOMS.get(key);
}
export async function prefetch(base) {
  const meta = await json(`${base}/shot.json`);
  await Promise.all([bytes(binOf(base, meta)), meta.room_ref ? roomData(rootOf(base), meta.room_ref.key) : null]);
}
const DEPTH_ONLY = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 });
function makeMaterial(m, hasCol, smooth) {
  const mat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color().setRGB(...(hasCol && !m.vcol_mix ? [1, 1, 1] : (m.color || [0.8, 0.8, 0.8]).map(s2l)), THREE.LinearSRGBColorSpace),
    roughness: m.rough ?? 0.6, metalness: m.metallic ?? 0, specularIntensity: Math.min(1, 2 * (m.spec ?? 0.3)),
    vertexColors: hasCol, side: m.cutaway ? THREE.FrontSide : THREE.DoubleSide, flatShading: smooth === false,
  });
  if (m.emission) { mat.emissive = new THREE.Color().setRGB(...(m.emission_color || m.color || [1, 1, 1]).map(s2l), THREE.LinearSRGBColorSpace); mat.emissiveIntensity = Math.min(1.2, m.emission * 0.6); }
  if (m.coat) { mat.clearcoat = m.coat; mat.clearcoatRoughness = 0.25; }
  return mat;
}
export class ShotPlayer {
  constructor(el, opts = {}) {
    this.el = el; this.opts = opts;
    el.classList.add('shot-player');
    el.innerHTML = '<canvas class="sp-canvas"></canvas><div class="sp-ovl-wrap"><div class="ovl"></div></div>'
      + '<div class="sp-msg" hidden></div><div class="sp-perf" hidden></div>'
      + '<button class="sp-follow" title="back to the shot\'s camera" hidden>follow the shot</button>';
    this.canvas = el.querySelector('canvas');
    this.ovlEl = el.querySelector('.ovl'); this.msgEl = el.querySelector('.sp-msg'); this.perfEl = el.querySelector('.sp-perf');
    this.followBtn = el.querySelector('.sp-follow');
    this.followBtn.addEventListener('click', () => this.follow());
    this.canvas.addEventListener('dblclick', () => this.follow());
    this.dpr = Math.min(window.devicePixelRatio || 1, opts.maxDpr || 1.5);
    this.r = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.r.outputColorSpace = THREE.SRGBColorSpace;
    this.r.toneMapping = THREE.NeutralToneMapping; this.r.toneMappingExposure = opts.exposure ?? 1.0;
    this.r.shadowMap.enabled = true; this.r.shadowMap.type = THREE.PCFSoftShadowMap; this.r.shadowMap.autoUpdate = false;
    this.r.setPixelRatio(this.dpr);
    this.env = new THREE.PMREMGenerator(this.r).fromScene(new RoomEnvironment(), 0.04).texture;
    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault(); this.lost = true;
      this.msgEl.textContent = 'The browser paused this 3D view; it comes back by itself.'; this.msgEl.hidden = false;
    });
    this.canvas.addEventListener('webglcontextrestored', () => {
      this.lost = false; this.msgEl.hidden = true; this.rooms = {};
      this.env = new THREE.PMREMGenerator(this.r).fromScene(new RoomEnvironment(), 0.04).texture;
      const b = this.base; this.base = null; this.shot = null; if (b) this.load(b).then(() => this.seek(this.t));
    });
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, W0 / H0, 0.005, 200); this.camera.up.set(0, 0, 1);
    this.free = false; this.t = 0; this.playing = null; this.objs = []; this.rooms = {}; this._token = 0; this._applied = '';
    this.visible = true; this.dirty = true; this.perf = { frames: 0, t0: performance.now(), ms: 0, fps: 0 };
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; if (this.visible) this.dirty = true; }).observe(el);
    new ResizeObserver(() => this._resize()).observe(el);
    this._loop = this._loop.bind(this); requestAnimationFrame(this._loop);
    if (PERF) this.perfEl.hidden = false;
  }
  get renderer() { return this.r; }
  togglePerf(on) { this.perfEl.hidden = !(on ?? this.perfEl.hidden); }
  async load(base) {
    const token = ++this._token;
    const meta = await json(`${base}/shot.json`);
    if (token !== this._token) return null;
    const [buf, room] = await Promise.all([bytes(binOf(base, meta)), meta.room_ref ? roomData(rootOf(base), meta.room_ref.key) : null]);
    if (token !== this._token) return null;
    const L = meta.layout, get = (k) => view(buf, L[k]);
    const sc = new THREE.Scene();
    sc.background = new THREE.Color().setRGB(...(meta.look.backdrop || [1, 1, 1]).map(s2l), THREE.LinearSRGBColorSpace);
    sc.environment = this.env; sc.environmentIntensity = 0.55;
    const lights = (meta.lights || []).slice().sort((a, b) => b.energy - a.energy);
    const e0 = lights.length ? lights[0].energy : 1;
    let key = null;
    lights.forEach((l, i) => {
      const d = new THREE.DirectionalLight(0xffffff, 2.4 * Math.sqrt(l.energy / e0));
      d.position.set(...l.location); d.target.position.set(...l.target);
      if (i === 0) { d.castShadow = true; d.shadow.mapSize.set(2048, 2048); d.shadow.radius = 6; d.shadow.bias = -0.0004; key = d; }
      sc.add(d); sc.add(d.target);
    });
    sc.add(new THREE.HemisphereLight(0xffffff, 0xd9dce2, 0.45));
    const objs = [], bbox = new THREE.Box3();
    for (const o of meta.objects) {
      const m = meta.materials[o.material] || {};
      const V = get(o.V), F = get(o.F);
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(V), 3));
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(F), 1));
      const hasCol = !!(o.C || o.vcol);
      if (hasCol) {
        const col = new Float32Array(V.length);
        if (o.C) { const C = get(o.C); for (let i = 0; i < C.length; i++) col[i] = LUT[C[i]]; } else col.fill(0.7);
        g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      }
      g.computeVertexNormals();
      const mat = makeMaterial(m, hasCol, o.smooth);
      const mesh = new THREE.Mesh(g, mat);
      mesh.castShadow = o.shadow !== false; mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      if (o.matrix) mesh.matrix.fromArray(o.matrix.flat()).transpose();
      sc.add(mesh);
      const rec = { o, m, mesh, mat };
      if (typeof o.alpha === 'string') rec.alpha = get(o.alpha); else rec.alpha0 = o.alpha ?? m.alpha ?? 1;
      if (typeof o.visible === 'string') rec.vis = get(o.visible); else rec.vis0 = o.visible ?? true;
      if (typeof o.xform === 'string') rec.xform = get(o.xform);
      if (typeof o.verts === 'string') { const Lv = L[o.verts]; rec.verts = { q: get(o.verts), lo: Lv.lo, sc: Lv.scale, frames: Lv.frames, nv: V.length / 3 }; mesh.frustumCulled = false; }
      if (typeof o.vcol === 'string') { const Lc = L[o.vcol]; rec.vcol = { c: get(o.vcol), frames: Lc.frames, nv: V.length / 3 }; }
      const canFade = rec.alpha || rec.alpha0 < 0.999;
      if (canFade) {
        const pre = new THREE.Mesh(g, DEPTH_ONLY); pre.matrixAutoUpdate = false; pre.frustumCulled = !rec.verts; pre.renderOrder = 1000;
        pre.visible = false; mesh.add(pre); rec.pre = pre;
      }
      if (/floor|cove|backdrop|^room_/i.test(o.name)) mesh.userData.scenery = true;
      else { g.computeBoundingBox(); const b = g.boundingBox.clone(); b.applyMatrix4(mesh.matrix); bbox.union(b); }
      objs.push(rec);
    }
    if (key && !bbox.isEmpty()) {
      const c = bbox.getCenter(new THREE.Vector3()), r = bbox.getSize(new THREE.Vector3()).length() * 0.75;
      const dir = key.position.clone().sub(key.target.position).normalize();
      key.target.position.copy(c); key.position.copy(c).addScaledVector(dir, 3 * r + 0.5);
      const s = key.shadow.camera; s.left = -r; s.right = r; s.top = r; s.bottom = -r; s.near = 0.01; s.far = 6 * r + 1; s.updateProjectionMatrix();
      key.shadow.normalBias = Math.max(0.0015, 2.5 * r / 2048);
    }
    for (let j = 0; j < objs.length; j++) {
      if (objs[j].verts) continue;
      const gj = objs[j].mesh.geometry, Pj = gj.attributes.position.array, Ij = gj.index.array;
      for (let i = 0; i < j; i++) {
        if (objs[i].verts) continue;
        const gi = objs[i].mesh.geometry, Pi = gi.attributes.position.array, Ii = gi.index.array;
        if (Pi.length !== Pj.length || Ii.length !== Ij.length || Ii.length < 30) continue;
        let same = true;
        for (let k = 0; k < Ii.length && same; k++) same = Ii[k] === Ij[k];
        for (let k = 0; k < Pi.length && same; k++) same = Math.abs(Pi[k] - Pj[k]) < 1e-4;
        if (!same) continue;
        objs[j].under = objs[i];
        Object.assign(objs[j].mat, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }); objs[j].mat.needsUpdate = true;
        break;
      }
    }
    try {
      for (const r of objs) if (r.pre) r.pre.visible = true;
      await this.r.compileAsync(sc, this.camera);
    } catch (e) {   }
    if (token !== this._token) { this._dispose(sc, objs); return null; }
    if (room) {
      const rm = this._roomMeshes(meta, room);
      for (const mesh of rm) sc.add(mesh);
    }
    const old = this.scene, oldObjs = this.objs;
    this.scene = sc; this.objs = objs; this.meta = meta; this.base = base; this.shot = meta.sid;
    this.fps = meta.fps || 30; this.n = meta.n_frames; this.duration = this.n / this.fps;
    this.cam = get(meta.camera);
    this.anchors = Object.fromEntries(Object.entries(meta.anchors || {}).map(([k, v]) => [k, get(v)]));
    this.camera.near = Math.max(0.002, meta.look.clip_start || 0.01);
    this.overlay = new Overlay(this.ovlEl, meta.overlay || {}, (name, t) => this._anchor(name, t));
    this.beats = (meta.overlay && meta.overlay.beats) || [];
    this._dispose(old, oldObjs);
    this.stop(); this.free = false; this.followBtn.hidden = true; this._applied = '';
    this._resize();
    this.seek(0);
    return this;
  }
  _roomMeshes(meta, room) {
    const ref = meta.room_ref, k = ref.key;
    let R = this.rooms[k];
    if (!R) {
      R = this.rooms[k] = { meshes: {} };
      for (const [kind, g] of Object.entries(room.geo)) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', g.pos); geom.setAttribute('normal', g.nrm);
        geom.setIndex(new THREE.BufferAttribute(kind === 'wall' ? new Uint32Array(g.idx.length) : g.idx, 1));
        const mesh = new THREE.Mesh(geom, null);
        mesh.matrixAutoUpdate = false; mesh.castShadow = kind !== 'floor'; mesh.receiveShadow = true;
        mesh.userData.scenery = true;
        R.meshes[kind] = mesh;
      }
    }
    for (const [kind, mesh] of Object.entries(R.meshes)) {
      const m = meta.materials[ref.materials?.[kind]] || {};
      const sig = JSON.stringify(m);
      if (mesh.userData.sig !== sig) { mesh.material?.dispose(); mesh.material = makeMaterial(m, false, true); mesh.userData.sig = sig; }
      if (kind === 'wall') {
        const g = room.geo.wall, dead = new Uint8Array(room.meta.n_pieces || 1);
        for (const p of ref.cut || []) dead[p] = 1;
        const idx = mesh.geometry.index, a = idx.array; let n = 0;
        for (let f = 0; f < g.piece.length; f++) if (!dead[g.piece[f]]) { a[n++] = g.idx[3 * f]; a[n++] = g.idx[3 * f + 1]; a[n++] = g.idx[3 * f + 2]; }
        mesh.geometry.setDrawRange(0, n); idx.needsUpdate = true;
      }
    }
    return Object.values(R.meshes);
  }
  _dispose(scene, objs) {
    for (const r of objs || []) { r.mesh.geometry.dispose(); r.mat.dispose(); }
    scene.traverse((o) => { if (o.isLight && o.shadow && o.shadow.map) { o.shadow.map.dispose(); o.shadow.map = null; } });
    scene.clear();
  }
  frameOf(t) { return Math.max(0, Math.min(this.n - 1, Math.round(t * this.fps))); }
  _setCamera(i) {
    const c = this.cam.subarray(11 * i, 11 * i + 11);
    const cam = this.camera;
    cam.position.set(c[0], c[1], c[2]); cam.up.set(0, 0, 1); cam.lookAt(c[3], c[4], c[5]);
    if (c[9]) cam.rotateZ(c[9] * Math.PI / 180);
    cam.fov = c[6]; cam.aspect = W0 / H0;
    cam.setViewOffset(W0, H0, c[7] * H0, -c[8] * H0, W0, H0);
    cam.updateProjectionMatrix();
    this._target = new THREE.Vector3(c[3], c[4], c[5]);
  }
  _anchor(name, t) {
    const a = this.anchors[name]; if (!a) return null;
    const i = this.frameOf(t);
    const p = new THREE.Vector3(a[3 * i], a[3 * i + 1], a[3 * i + 2]).project(this.camera);
    if (p.z > 1) return null;
    return [(p.x + 1) / 2 * W0, (1 - p.y) / 2 * H0];
  }
  seek(t) {
    if (!this.meta) return;
    this.t = Math.max(0, Math.min(this.duration - 1 / this.fps, t));
    const f = this.t * this.fps, i = this.frameOf(this.t);
    const key = `${f.toFixed(3)}`;
    if (key !== this._applied) {
      this._applied = key;
      for (const r of this.objs) {
        const vis = (r.vis ? !!r.vis[i] : !!r.vis0) && !(this._hideRe && this._hideRe.test(r.o.name));
        const al = r.alpha ? r.alpha[i] : r.alpha0;
        r.mesh.visible = vis && al > 0.002;
        const tr = al < 0.999;
        if (r.pre) r.pre.visible = r.mesh.visible && tr;
        if (!r.mesh.visible) continue;
        if (r.mat.transparent !== tr) { r.mat.transparent = tr; r.mat.needsUpdate = true; }
        r.mat.opacity = al; r.mat.depthWrite = !tr;
        r.mesh.castShadow = r.o.shadow !== false && !tr;
        if (r.xform) { r.mesh.matrix.fromArray(r.xform, 16 * i).transpose(); r.mesh.matrixWorldNeedsUpdate = true; }
        if (r.verts) this._verts(r, f);
        if (r.vcol) this._vcol(r, f);
      }
      for (const r of this.objs) {
        const u = r.under;
        if (!u || !r.mesh.visible || !u.mesh.visible || r.mat.opacity < 0.999) continue;
        const ea = r.mesh.matrix.elements, eb = u.mesh.matrix.elements; let same = true;
        for (let k = 0; k < 16 && same; k++) same = Math.abs(ea[k] - eb[k]) < 1e-6;
        if (same) { u.mesh.visible = false; if (u.pre) u.pre.visible = false; }
      }
      this.r.shadowMap.needsUpdate = true;
    }
    if (!this.free) this._setCamera(i);
    this.dirty = true;
  }
  _bracket(frames, f) {
    let k = 0; while (k < frames.length - 1 && frames[k + 1] <= f) k++;
    const k1 = Math.min(k + 1, frames.length - 1);
    const u = k1 === k ? 0 : Math.max(0, Math.min(1, (f - frames[k]) / (frames[k1] - frames[k])));
    return [k, k1, u];
  }
  _verts(r, f) {
    const { q, lo, sc, frames, nv } = r.verts, [k, k1, u] = this._bracket(frames, f);
    const pos = r.mesh.geometry.attributes.position.array, a = k * nv * 3, b = k1 * nv * 3;
    const s0 = sc[0], s1 = sc[1], s2 = sc[2], l0 = lo[0], l1 = lo[1], l2 = lo[2], w = 1 - u;
    for (let j = 0; j < nv * 3; j += 3) {
      pos[j] = ((q[a + j] + 32767) * w + (q[b + j] + 32767) * u) * s0 + l0;
      pos[j + 1] = ((q[a + j + 1] + 32767) * w + (q[b + j + 1] + 32767) * u) * s1 + l1;
      pos[j + 2] = ((q[a + j + 2] + 32767) * w + (q[b + j + 2] + 32767) * u) * s2 + l2;
    }
    r.mesh.geometry.attributes.position.needsUpdate = true; r.mesh.geometry.computeVertexNormals();
  }
  _vcol(r, f) {
    const { c, frames, nv } = r.vcol, [k, k1, u] = this._bracket(frames, f);
    const col = r.mesh.geometry.attributes.color.array, a = k * nv * 3, b = k1 * nv * 3;
    for (let j = 0; j < nv * 3; j++) col[j] = LUT[c[a + j]] * (1 - u) + LUT[c[b + j]] * u;
    r.mesh.geometry.attributes.color.needsUpdate = true;
  }
  play(t0, t1, speed = 1) {
    this.stop();
    return new Promise((resolve) => { this.playing = { t0, t1, speed, start: performance.now(), resolve }; });
  }
  stop() { if (this.playing) { const p = this.playing; this.playing = null; p.resolve(false); } }
  _loop(now) {
    requestAnimationFrame(this._loop);
    if (!this.meta || this.lost) return;
    const p = this.playing;
    if (p) {
      const t = p.t0 + (now - p.start) / 1000 * p.speed;
      if (t >= p.t1) { this.playing = null; this.seek(p.t1); p.resolve(true); }
      else if (this.visible) this.seek(t);
    }
    if (this.free && this.controls && this.controls.update()) this.dirty = true;
    if (this.dirty && this.visible && this.w) {
      const a = performance.now();
      this.r.render(this.scene, this.camera);
      if (this.overlay) this.overlay.seek(this.t);
      this.dirty = false;
      if (!this.perfEl.hidden) this._perf(performance.now() - a, now);
    }
  }
  _perf(ms, now) {
    const P = this.perf; P.frames++; P.ms += ms;
    if (now - P.t0 > 1000) {
      const i = this.r.info;
      this.perfEl.textContent = `${(P.frames * 1000 / (now - P.t0)).toFixed(0)} fps · ${(P.ms / P.frames).toFixed(1)} ms cpu/frame · ${i.render.calls} calls · `
        + `${(i.render.triangles / 1000).toFixed(0)}k tris · ${i.memory.geometries} geometries · ${i.memory.textures} textures · dpr ${this.dpr}`;
      P.frames = 0; P.ms = 0; P.t0 = now;
    }
  }
  redraw() { this.dirty = true; }
  setHidden(re) { this._hideRe = re || null; this._applied = ''; if (this.meta) this.seek(this.t); this.dirty = true; }
  _draw() { this.dirty = true; }
  enableOrbit(o = {}) {
    if (this.controls) return;
    const c = new OrbitControls(this.camera, this.canvas);
    c.enableDamping = true; c.dampingFactor = 0.12; c.enableZoom = !!o.zoom; c.enablePan = true;
    c.zoomToCursor = !!o.zoom; c.zoomSpeed = 0.9;
    c.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };
    this.canvas.style.touchAction = o.zoom ? 'none' : 'pan-y';
    this.controls = c;
    const g = { down: false, x: 0, y: 0, took: false };
    const take = () => {
      if (this.free) return;
      stopGlide(c);
      c.target.copy(this._target || new THREE.Vector3());
      const dist = this.camera.position.distanceTo(c.target) || 1;
      c.minDistance = 0.12 * dist; c.maxDistance = 2.5 * dist;
      this.free = true; g.took = g.down;
      if (this.opts.followButton !== false) this.followBtn.hidden = false;
      this.el.dispatchEvent(new CustomEvent('sp-free', { bubbles: true }));
    };
    this.canvas.addEventListener('pointerdown', (e) => { if (!g.down) Object.assign(g, { down: true, x: e.clientX, y: e.clientY, took: false }); }, true);
    this.canvas.addEventListener('pointermove', (e) => {
      if (!g.down || this.free || c.state === -1) return;
      if (Math.hypot(e.clientX - g.x, e.clientY - g.y) < (e.pointerType === 'touch' ? 10 : 3)) { e.stopImmediatePropagation(); return; }
      take();
    }, true);
    this.canvas.addEventListener('wheel', () => { if (c.enabled && c.enableZoom) take(); }, { capture: true, passive: true });
    c.addEventListener('end', () => { g.down = false; });
    const downs = new Map(); let lastTap = null;
    this.canvas.addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch') downs.set(e.pointerId, [performance.now(), e.clientX, e.clientY, downs.size]); }, true);
    this.canvas.addEventListener('pointerup', (e) => {
      const d = downs.get(e.pointerId); downs.delete(e.pointerId);
      if (!d || e.pointerType !== 'touch') return;
      const now = performance.now();
      const tap = d[3] === 0 && downs.size === 0 && now - d[0] < 300 && Math.hypot(e.clientX - d[1], e.clientY - d[2]) < 10;
      if (!tap) { lastTap = null; return; }
      if (lastTap && now - lastTap[0] < 350 && Math.hypot(e.clientX - lastTap[1], e.clientY - lastTap[2]) < 30) { lastTap = null; this.follow(); }
      else lastTap = [now, e.clientX, e.clientY];
    }, true);
    this.canvas.addEventListener('pointercancel', () => { if (g.took) this.follow(); g.down = false; g.took = false; });
    c.addEventListener('change', () => { this.dirty = true; });
    grabPan(c, () => this.scene, () => (this.free ? c.target : (this._target || c.target)));
  }
  follow() {
    this.free = false; this.followBtn.hidden = true;
    const c = this.controls;
    if (c) { stopGlide(c); c.minDistance = 0; c.maxDistance = Infinity; }
    if (this.meta) this._setCamera(this.frameOf(this.t));
    this.dirty = true;
    this.el.dispatchEvent(new CustomEvent('sp-follow', { bubbles: true }));
  }
  _resize() {
    const r = this.el.getBoundingClientRect();
    if (!r.width) return;
    const w = Math.round(r.width), h = Math.round(r.width * H0 / W0);
    if (w === this.w && h === this.h) return;
    this.w = w; this.h = h;
    this.r.setSize(w, h, true);
    this.el.style.height = h + 'px';
    this.ovlEl.style.transform = `scale(${w / W0})`;
    this.dirty = true;
  }
}
