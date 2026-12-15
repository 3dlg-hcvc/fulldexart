import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { grabPan, stopGlide } from './orbit_pan.js?v=r1214211418';
import { DEFAULTS, loadField, computeTerms, computeNP, turbo, mapValue } from './field.js?v=r1214211418';
const PARTS = [
  { id: 'faucet', base: 'data/faucet', label: 'Faucet lever', note: 'a slim lever turning about a tilted axis (the presentation\'s example)' },
  { id: 'oven', base: 'data/parts/oven', label: 'Oven door' },
  { id: 'drawer', base: 'data/parts/drawer', label: 'Drawer' },
  { id: 'lid', base: 'data/parts/lid', label: 'Toilet lid' },
  { id: 'knob', base: 'data/parts/knob', label: 'Microwave knob' },
  { id: 'fridge_door', base: 'data/parts/fridge_door', label: 'Refrigerator door' },
  { id: 'mw_door', base: 'data/parts/mw_door', label: 'Microwave door' },
  { id: 'cabinet_door', base: 'data/parts/cabinet_door', label: 'Wall-cabinet door' },
  { id: 'nightstand', base: 'data/parts/nightstand', label: 'Nightstand drawer' },
  { id: 'rack', base: 'data/parts/rack', label: 'Dishwasher rack' },
  { id: 'laptop', base: 'data/parts/laptop', label: 'Laptop screen' },
  { id: 'lamp_arm', base: 'data/parts/lamp_arm', label: 'Floor-lamp arm' },
  { id: 'toaster', base: 'data/parts/toaster', label: 'Toaster dial' },
  { id: 'fan_pole', base: 'data/parts/fan_pole', label: 'Fan pole' },
];
const SLIDER = {
  mu: ['friction coefficient μ', 0.3, 1.5, 0.01, (v) => `${v.toFixed(2)}  (φ = ${(Math.atan(v) * 180 / Math.PI).toFixed(0)}°)`],
  l0: ['comfortable span ℓ₀', 10, 100, 1, (v) => `${v.toFixed(0)} mm`],
  l1: ['largest span ℓ₁', 20, 140, 1, (v) => `${v.toFixed(0)} mm`],
  r_pad: ['pad size r<sub>pad</sub>', 3, 8, 0.25, (v) => `${v.toFixed(2)} mm`],
  r_min: ['smallest usable clearance r<sub>min</sub>', 1, 7, 0.25, (v) => `${v.toFixed(2)} mm`],
  d0: ['free edge δ₀', 2, 40, 1, (v) => `${v.toFixed(0)} mm`],
  d1: ['free edge δ₁', 5, 80, 1, (v) => `${v.toFixed(0)} mm`],
  S: ['safety multiplier S', 1, 3, 0.05, (v) => v.toFixed(2)],
  kappa: ['load weight κ', 0, 5, 0.1, (v) => v.toFixed(1)],
  dA: ['approach length d₀', 5, 80, 1, (v) => `${v.toFixed(0)} mm`],
  lz: ['torso length ℓ<sub>ζ</sub>', 0.02, 0.5, 0.01, (v) => `${(v * 100).toFixed(0)} cm`],
};
const TERMS = [
  { k: 'Q', field: 'pre', sym: 'Q', name: 'prehensile affordance field', tex: 'Q = g\\,\\Phi\\,A\\,\\tfrac12(1+\\omega)', what: 'How well a grasp positioned at the point can squeeze the part and drive its motion: the product of its four factors. Untick a factor to see the field without it.', toggles: true, giz: 'chord' },
  { k: 'g', field: 'pre', sym: 'g', name: 'geometric score', tex: 'g = 1 - \\max_k e_k', what: 'Whether two fingers can be placed at the ends of the part chord: the worst of the five conditions below (shown while g is selected). A chord that fails any of them is unusable.', giz: 'chord', uses: ['mu', 'l0', 'l1', 'r_pad', 'r_min', 'd0', 'd1'] },
  { k: 'e_cone', field: 'pre', parent: 'g', sym: 'e<sub>cone</sub>', name: '(i) friction cones', tex: 'e_{\\mathrm{cone}} = \\max\\big(\\angle(\\mathbf u,-\\mathbf n_p), \\angle(\\mathbf u,\\mathbf n_q)\\big)/\\varphi,\\quad \\varphi=\\arctan\\mu', what: 'The pads push along the chord u: each end must stay inside its friction cone of half-angle φ.', uses: ['mu'], giz: 'cones' },
  { k: 'e_span', field: 'pre', parent: 'g', sym: 'e<sub>span</sub>', name: '(ii) span', tex: 'e_{\\mathrm{span}} = (L-\\ell_0)/(\\ell_1-\\ell_0)', what: 'The chord\'s length L against the comfortable bound ℓ₀ and the maximum hand span ℓ₁.', uses: ['l0', 'l1'], giz: 'span' },
  { k: 'e_clear', field: 'pre', parent: 'g', sym: 'e<sub>clear</sub>', name: '(iii) clearance', tex: 'e_{\\mathrm{clear}} = \\max_{\\mathbf x\\in\\{\\mathbf p,\\mathbf q\\}}(r_{\\mathrm{pad}}-r(\\mathbf x))/(r_{\\mathrm{pad}}-r_{\\min})', what: 'The clearance r(x): the largest ball, up to the pad size, that touches the point from the reachable free space. Both pads need room.', uses: ['r_pad', 'r_min'], giz: 'balls' },
  { k: 'e_mat', field: 'pre', parent: 'g', sym: 'e<sub>mat</sub>', name: '(iv) material', tex: 'e_{\\mathrm{mat}} \\in \\{0, 1\\}', what: 'Whether the chord runs through the part\'s material (a squeeze across a gap holds nothing). Yes or no: no constant changes it.', giz: 'chord' },
  { k: 'e_edge', field: 'pre', parent: 'g', sym: 'e<sub>edge</sub>', name: '(v) free edge', tex: 'e_{\\mathrm{edge}} = (\\delta-\\delta_0)/(\\delta_1-\\delta_0)', what: 'The chord\'s midpoint must be close to the part\'s free edge (δ: its distance), within the thumb\'s reach.', uses: ['d0', 'd1'], giz: 'edge' },
  { k: 'phys', field: 'pre', sym: 'Φ', name: 'physics score', tex: '\\Phi = \\tfrac1Z\\frac{G}{1+\\kappa F_{\\mathrm{load}}}\\big(1-\\eta(1-1/S)\\big)\\prod_\\sigma\\min\\big(1,\\tfrac{F_{\\mathrm{grip}}G_\\sigma}{E_\\sigma}\\big)', what: 'How effectively a squeeze at the chord drives the motion: the effort G per newton of squeeze, less the load F_load the joint must hold; the share η carried by friction costs the safety multiplier S.', uses: ['S', 'kappa'], giz: 'forces' },
  { k: 'A', field: 'pre', sym: 'A', name: 'pad support', tex: 'A = \\prod_{\\mathbf x\\in\\{\\mathbf p,\\mathbf q\\}} \\big(a_{\\mathrm{cov}}(\\mathbf x)^{1-\\eta} a_{\\mathrm{flat}}(\\mathbf x)^{\\eta}\\big)^{1/2}', what: 'How much of each pad\'s disc lies on the part (coverage, for pressing) and on a nearly coplanar seat (flat support, for holding by friction). Measured from the surface: no constant changes it.', giz: 'pads' },
  { k: 'omega', field: 'pre', sym: 'ω', name: 'wrap', tex: '\\omega', what: 'The fraction of directions around the chord, within the part\'s cross-section, that open into the reachable free space within 35 mm. Measured from the geometry: no constant changes it.', giz: 'chord' },
  { k: 'np_Q', field: 'np', sym: 'Q<sub>np</sub>', name: 'non-prehensile affordance field', tex: 'Q_{\\mathrm{np}} = g_{\\mathrm{np}}\\,\\Phi_{\\mathrm{np}}\\,a_{\\mathrm{cov}}^{1-\\eta}a_{\\mathrm{flat}}^{\\eta}\\,\\zeta', what: 'Non-prehensile hand configurations have no opposition and no squeeze: the field scores a single contact region, with no chord. Push or pull follows from where the force points relative to the person.', giz: 'np', motion: true, uses: ['mu', 'r_pad', 'r_min', 'dA', 'S', 'kappa', 'lz'] },
  { k: 'np_g', field: 'np', sym: 'g<sub>np</sub>', name: 'geometric score', tex: 'g_{\\mathrm{np}} = 1-\\max\\big(e_{\\mathrm{clear}},\\ e_{\\mathrm{appr}}\\big)', what: 'The clearance condition for the single pad, and room for the hand to approach the contact (shown below while g_np is selected).', giz: 'np_room', motion: true, uses: ['r_pad', 'r_min', 'dA'] },
  { k: 'np_clear', field: 'np', parent: 'np_g', sym: 'e<sub>clear</sub>', name: 'clearance', tex: 'e_{\\mathrm{clear}} = (r_{\\mathrm{pad}}-r(\\mathbf p))/(r_{\\mathrm{pad}}-r_{\\min})', what: 'The prehensile clearance condition, for the single pad.', giz: 'np_ball', motion: true, uses: ['r_pad', 'r_min'] },
  { k: 'np_appr', field: 'np', parent: 'np_g', sym: 'e<sub>appr</sub>', name: 'approach', tex: 'e_{\\mathrm{appr}} = 1 - d_{\\mathcal R}(\\mathbf p)/d_0', what: 'd_R: the length of the reachable free space in front of the contact along its normal n. The hand needs d₀ of it to approach.', giz: 'np_room', motion: true, uses: ['dA'] },
  { k: 'np_phys', field: 'np', sym: 'Φ<sub>np</sub>', name: 'physics score', tex: '\\Phi_{\\mathrm{np}}:\\ G = e(\\mathbf p) = -\\mathbf n\\cdot\\mathbf v + \\mu\\lVert\\mathbf v_t\\rVert', what: 'The physics score for the single contact force: e(p) is the largest effort a pad can put into the motion per newton of normal force (v: the point\'s velocity, v_t its tangential part); the joint holds the single force\'s load; Z over the moving body\'s usable contacts.', giz: 'np_force', motion: true, uses: ['mu', 'S', 'kappa'] },
  { k: 'np_support', field: 'np', sym: 'a<sub>cov</sub><sup>1−η</sup>a<sub>flat</sub><sup>η</sup>', name: 'pad support', tex: 'a_{\\mathrm{cov}}(\\mathbf p)^{1-\\eta}\\,a_{\\mathrm{flat}}(\\mathbf p)^{\\eta}', what: 'The support under the pad, mixed by the friction share η as in the prehensile case (η = μ‖v_t‖ / e).', giz: 'np_pad', motion: true, uses: ['mu'] },
  { k: 'np_zeta', field: 'np', sym: 'ζ', name: 'torso preference', tex: '\\zeta(\\mathbf p) = \\exp\\big(-(d(\\mathbf p)-d_{\\min})/\\ell_\\zeta\\big)', what: 'Prefers contacts close to the torso of the body at the stance: d(p) is the distance to it, d_min the smallest over the part.', giz: 'np_torso', uses: ['lz'] },
];
const FIELDS = { pre: 'Prehensile affordance field', np: 'Non-prehensile affordance field' };
const lin = (c) => Math.pow(c, 2.2);
const el = (id) => document.getElementById(id);
const tex = (s, d = false) => (window.katex ? window.katex.renderToString(s, { throwOnError: false, displayMode: d }) : s);
let P = { ...DEFAULTS }, field = null, T = null, NP = null, term = TERMS[0], picked = null, partIdx = 0;
const cache = {};
function twoSided(mat) {
  mat.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader.replace('#include <normal_fragment_begin>',
      '#include <normal_fragment_begin>\n  normal = dot(normal, normalize(vViewPosition)) < 0.0 ? -normal : normal;');
  };
  return mat;
}
async function main() {
  const canvas = el('lab-canvas');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2)); renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0xeceef1);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.002, 20); camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas); controls.enableDamping = true;
  controls.zoomToCursor = true;
  grabPan(controls, () => scene);
  canvas.addEventListener('dblclick', () => { stopGlide(controls); controls.reset(); });
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.8); key.position.set(0.6, 0.8, 1.0); scene.add(key);
  const rim = new THREE.DirectionalLight(0xffffff, 0.6); rim.position.set(-0.8, -0.6, 0.5); scene.add(rim);
  const world = new THREE.Group(); scene.add(world);
  const gizmo = new THREE.Group(); scene.add(gizmo);
  let partMesh = null, colors = null, geo = null;
  function resize() {
    const r = canvas.parentElement.getBoundingClientRect();
    renderer.setSize(r.width, r.height, false); camera.aspect = r.width / Math.max(r.height, 1); camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas.parentElement); resize();
  async function loadPart(i) {
    partIdx = i; const p = PARTS[i];
    el('loading').hidden = false;
    if (!cache[p.id]) cache[p.id] = loadField(p.base);
    try { field = await cache[p.id]; } catch (e) { el('loading').textContent = `${p.label}: not computed yet`; return; }
    el('loading').hidden = true;
    world.clear(); gizmo.clear(); picked = null;
    geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(field.V, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(field.N, 3));
    geo.setIndex(new THREE.BufferAttribute(field.F, 1));
    colors = new Float32Array(field.n * 3); geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    partMesh = new THREE.Mesh(geo, twoSided(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, side: THREE.DoubleSide })));
    world.add(partMesh);
    if (field.bodyF && field.bodyF.length > 3) {
      const bg = new THREE.BufferGeometry();
      bg.setAttribute('position', new THREE.BufferAttribute(field.bodyV, 3)); bg.setIndex(new THREE.BufferAttribute(field.bodyF, 1)); bg.computeVertexNormals();
      const body = new THREE.Mesh(bg, twoSided(new THREE.MeshStandardMaterial({ color: 0xdfe1e6, roughness: 0.75, transparent: true, opacity: 0.5, depthWrite: false, side: THREE.DoubleSide })));
      body.renderOrder = 2; world.add(body);
    }
    const a = new THREE.Vector3(...field.meta.axis).normalize(), o = new THREE.Vector3(...field.meta.joint_origin);
    geo.computeBoundingSphere(); const bs = geo.boundingSphere;
    const len = Math.max(0.06, 2.2 * bs.radius);
    const ax = new THREE.Mesh(new THREE.CylinderGeometry(0.0009 * len / 0.11, 0.0009 * len / 0.11, len, 12), new THREE.MeshStandardMaterial({ color: 0x5b2fa8 }));
    const c = bs.center.clone(); const s = c.clone().sub(o).dot(a);
    ax.position.copy(o.clone().addScaledVector(a, s)); ax.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), a);
    world.add(ax);
    controls.target.copy(bs.center);
    const dist = 1.25 * bs.radius / Math.sin(Math.min(camera.fov * Math.PI / 180, 2 * Math.atan(Math.tan(camera.fov * Math.PI / 360) * camera.aspect)) / 2);
    const dv = new THREE.Vector3(), m = field.meta.np;
    if (m && m.has_torso && m.torso) {
      dv.set(m.torso[0] - bs.center.x, m.torso[1] - bs.center.y, m.torso[2] - bs.center.z).normalize();
      dv.z = Math.max(dv.z, 0.3); dv.normalize();
      const side = new THREE.Vector3().crossVectors(dv, new THREE.Vector3(0, 0, 1)); if (side.lengthSq() > 1e-6) dv.addScaledVector(side.normalize(), 0.3).normalize();
    } else {
      const Tq = computeTerms(field, DEFAULTS), idx = [...Array(field.n).keys()].filter((k) => Tq.usable[k]).sort((x, y) => Tq.Q[y] - Tq.Q[x]).slice(0, Math.max(20, Math.floor(0.05 * field.n)));
      idx.forEach((k) => dv.add(new THREE.Vector3().fromArray(field.N, 3 * k)));
      if (field.bodyF && field.bodyF.length > 3) {
        const cb = new THREE.Vector3(); const nb = field.bodyV.length / 3;
        for (let k = 0; k < nb; k += 7) cb.add(new THREE.Vector3().fromArray(field.bodyV, 3 * k));
        cb.multiplyScalar(7 / nb);
        const away = bs.center.clone().sub(cb); away.z = 0;
        if (away.lengthSq() > 1e-8) dv.normalize().addScaledVector(away.normalize(), 1.2);
      }
      if (dv.lengthSq() < 1e-9) dv.set(-0.62, 0.78, 0.38);
      dv.normalize(); dv.z += 0.45; dv.normalize();
      const side = new THREE.Vector3().crossVectors(dv, new THREE.Vector3(0, 0, 1)); if (side.lengthSq() > 1e-6) dv.addScaledVector(side.normalize(), 0.35).normalize();
    }
    P.sense = 1;
    camera.position.copy(bs.center).addScaledVector(dv, dist);
    controls.minDistance = 0.1 * dist; controls.maxDistance = 4 * dist;
    camera.near = dist / 200; camera.far = dist * 50; camera.updateProjectionMatrix(); controls.update(); controls.saveState();
    computeEffective(); renderCard();
    el('part-note').textContent = field.meta.note || PARTS[i].note || '';
    document.querySelectorAll('#parts button').forEach((b, k) => b.classList.toggle('on', k === i));
    recolor();
    picked = field.meta.hero ?? null; if (picked !== null) showPoint(picked);
  }
  let effective = {};
  function mapOf(k, P_) {
    const T_ = computeTerms(field, P_), N_ = computeNP(field, P_), out = new Float32Array(field.n);
    for (let i = 0; i < field.n; i++) { const v = mapValue(k, T_, field, i, N_); out[i] = v === null ? -1 : v; }
    return out;
  }
  function computeEffective() {
    effective = {};
    const base = {};
    for (const t of TERMS) {
      const uses = t.uses || []; if (!uses.length) continue;
      const m0 = base[t.k] || (base[t.k] = mapOf(t.k, DEFAULTS));
      effective[t.k] = uses.filter((u) => {
        const [, lo, hi] = SLIDER[u];
        for (const v of [lo, hi]) {
          const m1 = mapOf(t.k, { ...DEFAULTS, [u]: v });
          for (let i = 0; i < field.n; i++) if (Math.abs(m1[i] - m0[i]) > 1e-4) return true;
        }
        return false;
      });
    }
    for (const t of TERMS) {
      if (!t.motion || !field.meta.np) continue;
      const m0 = base[t.k] || (base[t.k] = mapOf(t.k, DEFAULTS)), m1 = mapOf(t.k, { ...DEFAULTS, sense: -1 });
      let ch = false; for (let i = 0; i < field.n && !ch; i++) if (Math.abs(m1[i] - m0[i]) > 1e-4) ch = true;
      effective[t.k + ':sense'] = ch;
    }
  }
  function recolor() {
    if (!field) return;
    T = computeTerms(field, P);
    NP = computeNP(field, P);
    for (let i = 0; i < field.n; i++) {
      const v = mapValue(term.k, T, field, i, NP);
      const cc = v === null ? [0.74, 0.75, 0.78] : turbo(v);
      colors[3 * i] = lin(cc[0]); colors[3 * i + 1] = lin(cc[1]); colors[3 * i + 2] = lin(cc[2]);
    }
    geo.attributes.color.needsUpdate = true;
    if (picked !== null) showPoint(picked);
  }
  function renderCard() {
    const card = el('card');
    let h = `<div class="tname"><span class="tsym">${term.sym}</span> ${term.name}</div><div class="tf">${tex(term.tex, true)}</div><p class="what">${term.what}</p>`;
    if (term.toggles) {
      h += `<div class="toggles">${[['w_g', 'g', 'geometry'], ['w_phys', 'Φ', 'physics'], ['w_A', 'A', 'pad support'], ['w_omega', 'ω', 'wrap']]
        .map(([k, s, n]) => `<label><input type="checkbox" data-w="${k}" ${P[k] ? 'checked' : ''}> <b>${s}</b> ${n}</label>`).join('')}</div>`;
    }
    const senseOn = !!(term.motion && field && field.meta.np && effective[term.k + ':sense'] !== false);
    if (senseOn) {
      h += `<div class="sense">the part's motion: <label><input type="radio" name="sense" value="1" ${P.sense > 0 ? 'checked' : ''}> opening</label>`
        + `<label><input type="radio" name="sense" value="-1" ${P.sense < 0 ? 'checked' : ''}> closing</label></div>`;
    }
    if (term.field === 'np' && field && !field.meta.np) h += '<p class="what"><b>No non-prehensile field for this part.</b></p>';
    const offer = field && effective[term.k] ? effective[term.k] : (term.uses || []);
    const idle = (term.uses || []).filter((k) => !offer.includes(k));
    for (const k of offer) {
      const [lab, lo, hi, st] = SLIDER[k];
      h += `<label class="sl"><span>${lab}</span><input type="range" data-k="${k}" min="${lo}" max="${hi}" step="${st}" value="${P[k]}"><output data-o="${k}"></output></label>`;
    }
    if (idle.length) h += `<p class="idle">Not offered on this part, as they change nothing here: ${idle.map((k) => SLIDER[k][0]).join(', ')}.</p>`;
    if (offer.length || term.toggles || senseOn) h += '<button id="reset" class="reset">reset to the paper\'s values</button>';
    card.innerHTML = h;
    card.querySelectorAll('output').forEach((o) => { o.textContent = SLIDER[o.dataset.o][4](P[o.dataset.o]); });
    let pend = false;
    card.querySelectorAll('input[type=range]').forEach((inp) => inp.addEventListener('input', () => {
      P[inp.dataset.k] = Number(inp.value); card.querySelector(`[data-o="${inp.dataset.k}"]`).textContent = SLIDER[inp.dataset.k][4](P[inp.dataset.k]);
      if (!pend) { pend = true; requestAnimationFrame(() => { pend = false; recolor(); }); }
    }));
    card.querySelectorAll('input[type=checkbox]').forEach((inp) => inp.addEventListener('change', () => { P[inp.dataset.w] = inp.checked ? 1 : 0; recolor(); }));
    card.querySelectorAll('input[name=sense]').forEach((inp) => inp.addEventListener('change', () => { P.sense = Number(inp.value); recolor(); }));
    const rs = card.querySelector('#reset');
    if (rs) rs.addEventListener('click', () => { P = { ...DEFAULTS }; renderCard(); recolor(); });
    const isQ = term.k === 'Q' || term.k === 'np_Q', isE = term.k.startsWith('e_') || term.k === 'np_clear' || term.k === 'np_appr';
    el('leg-lo').textContent = isQ ? 'best' : isE ? 'no violation' : term.k === 'np_zeta' ? 'near the torso' : 'high';
    el('leg-hi').textContent = isQ ? 'worst' : isE ? 'fails' : term.k === 'np_zeta' ? 'far' : 'low';
  }
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
  canvas.addEventListener('pointerdown', (e) => { canvas._down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', (e) => {
    if (e.button !== 0 || e.shiftKey || e.ctrlKey || e.metaKey) return;
    if (!partMesh || !canvas._down || Math.hypot(e.clientX - canvas._down[0], e.clientY - canvas._down[1]) > 4) return;
    const r = canvas.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObject(partMesh)[0]; if (!hit) return;
    let best = hit.face.a, bd = Infinity;
    for (const k of [hit.face.a, hit.face.b, hit.face.c]) { const d = hit.point.distanceToSquared(new THREE.Vector3().fromArray(field.V, 3 * k)); if (d < bd) { bd = d; best = k; } }
    picked = best; showPoint(best);
  });
  const M = (c, op = 1) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.4, transparent: op < 1, opacity: op, depthWrite: op >= 1 });
  const S = () => (geo.boundingSphere.radius / 0.06);
  function seg(a, b, r, m) { const g = new THREE.CylinderGeometry(r, r, a.distanceTo(b), 10); const x = new THREE.Mesh(g, m); x.position.copy(a.clone().add(b).multiplyScalar(0.5)); x.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize()); return x; }
  function cone(apex, axis, half, h, m) { const g = new THREE.ConeGeometry(h * Math.tan(half * Math.PI / 180), h, 48, 1, true); g.translate(0, -h / 2, 0); const x = new THREE.Mesh(g, m); x.position.copy(apex); x.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), axis.clone().normalize()); return x; }
  function ball(c, r, m) { const x = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), m); x.position.copy(c); return x; }
  function arrow(from, dir, len, col) { return new THREE.ArrowHelper(dir.clone().normalize(), from, len, col, Math.min(0.3 * len, 0.004 * S()), 0.0018 * S()); }
  function showPoint(i) {
    gizmo.clear();
    const v3 = (A, k) => new THREE.Vector3(A[3 * k], A[3 * k + 1], A[3 * k + 2]);
    const p = v3(field.V, i), np_ = v3(field.N, i);
    gizmo.add(ball(p, 0.0008 * S(), M(0x141820)));
    const rows = []; const f2 = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : '–');
    const has = field.ok[i] > 0;
    const q = has ? v3(field.Q, i) : null, nq = has ? v3(field.nq, i) : null;
    const chord = () => { if (!has) return; gizmo.add(seg(p, q, 0.00032 * S(), M(0x141820))); gizmo.add(ball(q, 0.0008 * S(), M(0x141820))); };
    if (term.giz !== 'none' && !has) rows.push(['chord', 'none here: no ray leaves the part where a pad can reach']);
    if (has) switch (term.giz) {
      case 'cones': {
        chord(); const phi = Math.atan(P.mu) * 180 / Math.PI, h = 0.009 * S();
        gizmo.add(cone(p, np_, phi, h, M(0x2166ac, 0.25))); gizmo.add(cone(q, nq, phi, h, M(0x2166ac, 0.25)));
        rows.push(['tilt at p, q', `${f2(field.tilt_p[i], 0)}°, ${f2(field.tilt_q[i], 0)}°`], ['cone half-angle φ', `${phi.toFixed(0)}°`], ['e_cone', f2(T.e_cone[i])]);
        break;
      }
      case 'span': chord(); rows.push(['chord length L', `${f2(field.L_mm[i], 1)} mm`], ['ℓ₀, ℓ₁', `${P.l0}, ${P.l1} mm`], ['e_span', f2(T.e_span[i])]); break;
      case 'balls': {
        chord();
        for (const [x, n_, r] of [[p, np_, field.r_p[i]], [q, nq, field.r_q[i]]]) {
          const rr = Math.min(r, P.r_pad); if (rr <= 0) continue;
          gizmo.add(ball(x.clone().addScaledVector(n_, rr / 1000), rr / 1000, M(rr >= P.r_pad - 1e-6 ? 0x2166ac : rr > P.r_min ? 0xd9822b : 0xc62828, 0.35)));
        }
        rows.push(['clearance r(p), r(q)', `${f2(Math.min(field.r_p[i], 8), 1)}, ${f2(Math.min(field.r_q[i], 8), 1)} mm`], ['r_pad, r_min', `${P.r_pad}, ${P.r_min} mm`], ['e_clear', f2(T.e_clear[i])]);
        break;
      }
      case 'edge': {
        chord(); const m = p.clone().add(q).multiplyScalar(0.5); const n = p.clone().sub(q).normalize();
        for (const [r, c] of [[P.d0, 0x2166ac], [P.d1, 0xc62828]]) {
          const ring = new THREE.Mesh(new THREE.TorusGeometry(r / 1000, 0.00025 * S(), 8, 96), M(c, 0.85)); ring.position.copy(m); ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n); gizmo.add(ring);
        }
        rows.push(['nearest free edge δ', field.edge_mm[i] > 1e5 ? 'none within reach' : `${f2(field.edge_mm[i], 1)} mm`], ['rings', `δ₀ = ${P.d0} mm (blue), δ₁ = ${P.d1} mm (red)`], ['e_edge', f2(T.e_edge[i])]);
        break;
      }
      case 'forces': {
        chord();
        for (const [x, fx] of [[p, v3(field.fP, i)], [q, v3(field.fQ, i)]]) { const L = fx.length(); if (L > 0.05) gizmo.add(arrow(x.clone().addScaledVector(fx.clone().normalize(), -0.012 * S() * L), fx, 0.012 * S() * L, 0x2166ac)); }
        rows.push(['effort G', `${f2(field.G[i], 3)} per N of squeeze`], ['held by the joint F + M/l', f2(field.F_net[i] + field.M_perp[i] / field.meta.support_half_m, 2)],
          ['friction share η', f2(field.rho[i])], ['Φ (of the best)', T.usable[i] ? f2(T.phys[i]) : 'unusable']);
        break;
      }
      case 'pads': {
        chord(); const r = P.r_pad / 1000;
        for (const [x, n_] of [[p, np_], [q, nq]]) { const d = new THREE.Mesh(new THREE.CircleGeometry(r, 40), M(0x2166ac, 0.45)); d.position.copy(x.clone().addScaledVector(n_, 0.0004)); d.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n_); gizmo.add(d); }
        rows.push(['coverage a_cov', f2(field.cov[i])], ['flat seat a_flat', f2(field.flat[i])], ['friction share η', f2(field.rho[i])], ['A', f2(T.A[i])]);
        break;
      }
      default:
        chord();
        if (term.k === 'Q') rows.push(['g · Φ · A · ½(1+ω)', `${f2(T.g[i])} · ${T.usable[i] ? f2(T.phys[i]) : '–'} · ${f2(T.A[i])} · ${f2(0.5 + 0.5 * field.omega[i])}`], ['Q (of the best)', T.usable[i] && T.bestQ > 0 ? f2(T.Q[i] / T.bestQ) : 'unusable']);
        if (term.k === 'g') rows.push(['e_cone · e_span · e_clear', `${f2(T.e_cone[i])} · ${f2(T.e_span[i])} · ${f2(T.e_clear[i])}`], ['e_mat · e_edge', `${f2(T.e_mat[i])} · ${f2(T.e_edge[i])}`], ['g', f2(T.g[i])]);
        if (term.k === 'omega') rows.push(['ω', f2(field.omega[i])]);
        if (term.k === 'e_mat') rows.push(['through the material', field.e_mat[i] > 0.5 ? 'no' : 'yes']);
    }
    if (term.field === 'np' && NP) {
      gizmo.clear(); rows.length = 0;
      gizmo.add(ball(p, 0.0008 * S(), M(0x141820)));
      const fv = new THREE.Vector3(NP.f[3 * i], NP.f[3 * i + 1], NP.f[3 * i + 2]);
      const v = v3(field.np_v, i).multiplyScalar(P.sense || 1);
      const force = () => { if (NP.e[i] > 1e-9) gizmo.add(arrow(p.clone().addScaledVector(fv.clone().normalize(), -0.02 * S()), fv, 0.02 * S(), NP.pull[i] ? 0x2f8f5b : 0x2166ac)); };
      const motion = () => { if (v.length() > 1e-9) gizmo.add(arrow(p.clone().addScaledVector(np_, 0.0015 * S()), v, 0.014 * S(), 0x5b2fa8)); };
      const can = NP.e[i] > 1e-9 && field.np_valid[i] > 0;
      if (!can) rows.push(['e(p)', `${f2(NP.e[i], 3)}: a pad here cannot drive this motion`]);
      switch (term.giz) {
        case 'np': force(); motion();
          rows.push(['g_np · Φ_np · support · ζ', `${f2(NP.g[i])} · ${NP.usable[i] ? f2(NP.phys[i]) : '–'} · ${f2(NP.support[i])} · ${f2(NP.zeta[i])}`],
            ['Q_np (of the best)', NP.usable[i] && NP.bestQ > 0 ? f2(NP.Q[i] / NP.bestQ) : 'unusable'], ['the force', NP.e[i] > 1e-9 ? (NP.pull[i] ? 'a pull (toward the person)' : 'a push (away from the person)') : '–']);
          break;
        case 'np_force': force(); motion();
          rows.push(['velocity v (purple), force (blue push / green pull)', ''], ['e(p) = −n·v + μ‖v_t‖', f2(NP.e[i], 3)], ['friction share η', f2(NP.eta[i])],
            ['load on the joint F_load', f2(NP.F_load[i], 2)], ['weight factor', f2(NP.load[i])], ['Φ_np (of the best)', NP.usable[i] ? f2(NP.phys[i]) : 'unusable']);
          break;
        case 'np_room': case 'np_ball': {
          const r = Math.min(field.np_r[i], P.r_pad);
          if (r > 0) gizmo.add(ball(p.clone().addScaledVector(np_, r / 1000), r / 1000, M(r >= P.r_pad - 1e-6 ? 0x2166ac : r > P.r_min ? 0xd9822b : 0xc62828, 0.35)));
          if (term.giz === 'np_room') {
            const d = field.np_dR[i] / 1000, d0 = P.dA / 1000;
            if (d > 0) gizmo.add(seg(p, p.clone().addScaledVector(np_, d), 0.00045 * S(), M(0x2166ac)));
            if (d0 > d) gizmo.add(seg(p.clone().addScaledVector(np_, d), p.clone().addScaledVector(np_, d0), 0.00045 * S(), M(0xc62828, 0.5)));
          }
          rows.push(['clearance r(p)', `${f2(Math.min(field.np_r[i], 8), 1)} mm`], ['e_clear', f2(NP.e_clear[i])],
            ['free length in front d_R', `${f2(field.np_dR[i], 0)} mm${field.np_dR[i] >= 79.5 ? '+' : ''} (blue), needed d₀ = ${P.dA} mm`], ['e_appr', f2(NP.e_appr[i])], ['g_np', f2(NP.g[i])]);
          break;
        }
        case 'np_pad': {
          const r = P.r_pad / 1000; const d = new THREE.Mesh(new THREE.CircleGeometry(r, 40), M(0x2166ac, 0.45)); d.position.copy(p.clone().addScaledVector(np_, 0.0004)); d.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), np_); gizmo.add(d);
          rows.push(['coverage a_cov', f2(field.np_cov[i])], ['flat support a_flat', f2(field.np_flat[i])], ['friction share η', f2(NP.eta[i])], ['support', f2(NP.support[i])]);
          break;
        }
        case 'np_torso': {
          const m = field.meta.np;
          if (m.has_torso) {
            const t = new THREE.Vector3(...m.torso);
            gizmo.add(ball(t, 0.02, M(0x8a5a2b, 0.8)));
            gizmo.add(seg(p, t, 0.0006 * S(), M(0x8a5a2b, 0.7)));
            rows.push(['distance to the torso d(p)', `${f2(field.np_d[i] * 100, 1)} cm`], ['nearest on the part d_min', `${f2(m.d_min * 100, 1)} cm`], ['ζ', f2(NP.zeta[i])]);
          } else rows.push(['torso', 'this part has no episode: no stance, ζ = 1']);
          break;
        }
        default: break;
      }
    }
    el('readout').innerHTML = rows.map(([k, v]) => `<div class="row"><span>${k}</span><b>${v}</b></div>`).join('');
  }
  el('parts').innerHTML = PARTS.map((p, k) => `<button data-i="${k}">${p.label}</button>`).join('');
  el('parts').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) loadPart(Number(b.dataset.i)); });
  function renderTerms() {
    const open = term.parent || term.k;
    let h = '';
    for (const fk of Object.keys(FIELDS)) {
      h += `<div class="tg">${FIELDS[fk]}</div>`;
      for (const t of TERMS.filter((x) => x.field === fk)) {
        if (t.parent && t.parent !== open) continue;
        const kids = TERMS.some((x) => x.parent === t.k);
        h += `<button data-k="${t.k}" class="${t === term ? 'on' : ''}${t.parent ? ' child' : ''}${t.field === fk && !t.parent && t.k !== 'Q' && t.k !== 'np_Q' ? ' factor' : ''}">`
          + `<span class="sym">${t.sym}</span><span class="nm">${t.name}${kids ? (open === t.k ? ' ▾' : ' ▸') : ''}</span></button>`;
      }
    }
    el('terms').innerHTML = h;
  }
  el('terms').addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    term = TERMS.find((t) => t.k === b.dataset.k);
    renderTerms(); renderCard(); recolor();
  });
  renderTerms();
  renderCard();
  await loadPart(0);
  (function loop() { controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();
  window.LAB = { camera, controls, scene, parts: PARTS.map((p) => p.id), get picked() { return picked; }, loadPart, setTerm: (k) => { term = TERMS.find((t) => t.k === k); renderTerms(); renderCard(); recolor(); }, terms: TERMS,
    get P() { return P; }, get field() { return field; }, get T() { return T; }, get NP() { return NP; }, colors: () => colors, recolor, effective: () => effective };
}
main().catch((e) => { el('readout').textContent = 'Could not load the field: ' + e.message; console.error(e); });
