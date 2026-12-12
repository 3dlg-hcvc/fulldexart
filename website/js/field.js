import { bytes } from './bytes.js?v=r1211171930';
export const DEFAULTS = { mu: 0.8391, l0: 70, l1: 100, r_pad: 8, r_min: 2.5, d0: 20, d1: 50, S: 1.5, kappa: 1.0,
  w_g: 1, w_phys: 1, w_A: 1, w_omega: 1, dA: 40, lz: 0.1, F_grip: 8, sense: 1 };
export async function loadField(base = 'data/faucet') {
  const meta = await (await fetch(`${base}.json`, { cache: 'no-cache' })).json();
  const buf = await bytes(`${base}.bin.gz`);
  const get = (k) => {
    const L = meta.layout[k];
    return L.dtype === 'u32' ? new Uint32Array(buf, L.offset, L.count) : new Float32Array(buf, L.offset, L.count);
  };
  const f = { meta };
  for (const k of Object.keys(meta.layout)) f[k] = get(k);
  f.n = meta.layout.ok.count;
  return f;
}
const clip01 = (x) => Math.max(0, Math.min(1, x));
export function computeTerms(f, P) {
  const n = f.n, phi = Math.atan(P.mu) * 180 / Math.PI;
  const out = {};
  for (const k of ['e_cone', 'e_span', 'e_clear', 'e_mat', 'e_edge', 'g', 'phys', 'A', 'omega', 'Q', 'raw']) out[k] = new Float32Array(n);
  out.usable = new Uint8Array(n);
  const l = f.meta.support_half_m;
  let ref = 0;
  for (let i = 0; i < n; i++) {
    if (!f.ok[i]) { out.e_cone[i] = out.e_span[i] = out.e_clear[i] = out.e_mat[i] = out.e_edge[i] = 1; continue; }
    const ec = clip01(Math.max(f.tilt_p[i], f.tilt_q[i]) / phi);
    const es = clip01((f.L_mm[i] - P.l0) / Math.max(P.l1 - P.l0, 1e-6));
    const margin = (r) => (r > 0 ? clip01((P.r_pad - Math.min(r, P.r_pad)) / Math.max(P.r_pad - P.r_min, 1e-6)) : 1);
    const er = Math.max(margin(f.r_p[i]), margin(f.r_q[i]));
    const em = f.e_mat[i];
    const ee = f.edge_mm[i] > 1e5 ? 1 : clip01((f.edge_mm[i] - P.d0) / Math.max(P.d1 - P.d0, 1e-6));
    const worst = Math.max(ec, es, er, em, ee);
    out.e_cone[i] = ec; out.e_span[i] = es; out.e_clear[i] = er; out.e_mat[i] = em; out.e_edge[i] = ee;
    const usable = worst < 0.99;
    out.usable[i] = usable ? 1 : 0;
    out.g[i] = usable ? 1 - worst : 0;
    const rho = f.rho[i];
    const raw = Math.max(0, f.G[i] / (1 + P.kappa * (f.F_net[i] + f.M_perp[i] / l))) * (1 - rho * (1 - 1 / P.S)) * f.load_q[i];
    out.raw[i] = raw;
    if (usable && raw > ref) ref = raw;
    out.A[i] = Math.pow(Math.max(f.cov[i], 0.05), 1 - rho) * Math.pow(Math.max(f.flat[i], 0.05), rho);
    out.omega[i] = f.omega[i];
  }
  let best = -1, bq = -1;
  for (let i = 0; i < n; i++) {
    if (!out.usable[i]) continue;
    out.phys[i] = ref > 0 ? clip01(out.raw[i] / ref) : 0;
    const q = Math.pow(out.g[i], P.w_g) * Math.pow(out.phys[i], P.w_phys) * Math.pow(Math.max(out.A[i], 0.05), P.w_A)
      * Math.pow(0.5 + 0.5 * out.omega[i], P.w_omega);
    out.Q[i] = q;
    if (q > bq) { bq = q; best = i; }
  }
  out.best = best; out.bestQ = bq;
  return out;
}
export function computeNP(f, P) {
  const m = f.meta.np;
  if (!m || !f.np_v) return null;
  const n = f.n, mu = P.mu, s = P.sense ?? 1, a = m.axis, c = m.centre, l = m.half;
  const rev = m.joint_type === 'revolute' || m.joint_type === 'continuous';
  const out = {};
  for (const k of ['e', 'eta', 'F_load', 'load', 'raw', 'e_clear', 'e_appr', 'g', 'phys', 'support', 'zeta', 'Q']) out[k] = new Float32Array(n);
  out.usable = new Uint8Array(n); out.pull = new Uint8Array(n); out.f = new Float32Array(3 * n);
  let Z = 0;
  for (let i = 0; i < n; i++) {
    const nx = f.N[3 * i], ny = f.N[3 * i + 1], nz = f.N[3 * i + 2];
    const ox = f.np_v[3 * i], oy = f.np_v[3 * i + 1], oz = f.np_v[3 * i + 2];
    const vx = s * ox, vy = s * oy, vz = s * oz;
    const vn = nx * vx + ny * vy + nz * vz;
    const tx = vx - vn * nx, ty = vy - vn * ny, tz = vz - vn * nz, vt = Math.hypot(tx, ty, tz);
    const e = -vn + mu * vt;
    const ux = vt > 1e-12 ? tx / vt : 0, uy = vt > 1e-12 ? ty / vt : 0, uz = vt > 1e-12 ? tz / vt : 0;
    const fx = -nx + mu * ux, fy = -ny + mu * uy, fz = -nz + mu * uz;
    out.f[3 * i] = fx; out.f[3 * i + 1] = fy; out.f[3 * i + 2] = fz;
    const eta = e > 1e-9 ? clip01(mu * vt / Math.max(e, 1e-9)) : 1;
    const px = f.V[3 * i] - c[0], py = f.V[3 * i + 1] - c[1], pz = f.V[3 * i + 2] - c[2];
    const Mx = py * fz - pz * fy, My = pz * fx - px * fz, Mz = px * fy - py * fx;
    let Fh, Mh;
    if (rev) {
      Fh = Math.hypot(fx, fy, fz);
      const ma = Mx * a[0] + My * a[1] + Mz * a[2]; Mh = Math.hypot(Mx - ma * a[0], My - ma * a[1], Mz - ma * a[2]);
    } else {
      const fa = fx * a[0] + fy * a[1] + fz * a[2]; Fh = Math.hypot(fx - fa * a[0], fy - fa * a[1], fz - fa * a[2]);
      Mh = Math.hypot(Mx, My, Mz);
    }
    const Fl = Fh + Mh / l;
    let q = 1;
    if ((P.weight ?? 'driven') === 'both') {
      for (const [Es, sg] of [[m.E_open, 1], [m.E_hold, -1]]) {
        if (!(Es > 0)) continue;
        const wx = sg * ox, wy = sg * oy, wz = sg * oz, wn = nx * wx + ny * wy + nz * wz;
        const Gs = Math.max(0, -wn + mu * Math.hypot(wx - wn * nx, wy - wn * ny, wz - wn * nz));
        q *= Math.min(1, (P.F_grip ?? 8) * Gs / Es);
      }
    } else {
      const Ed = s > 0 ? m.E_open : m.E_hold;
      if (Ed > 0) q = Math.min(1, (P.F_grip ?? 8) * Math.max(0, e) / Ed);
    }
    const valid = f.np_valid[i] > 0;
    const raw = valid && e > 0 ? e / (1 + P.kappa * Fl) * (1 - eta * (1 - 1 / P.S)) * q : 0;
    const r = f.np_r[i];
    const ec = r > 0 ? clip01((P.r_pad - Math.min(r, P.r_pad)) / Math.max(P.r_pad - P.r_min, 1e-6)) : 1;
    const ea = clip01(1 - f.np_dR[i] / Math.max(P.dA, 1e-6));
    const worst = Math.max(ec, ea), usable = valid && e > 1e-9 && worst < 0.99;
    out.e[i] = e; out.eta[i] = eta; out.F_load[i] = Fl; out.load[i] = q; out.raw[i] = raw; out.e_clear[i] = ec; out.e_appr[i] = ea;
    out.usable[i] = usable ? 1 : 0; out.g[i] = usable ? 1 - worst : 0;
    if (usable && raw > Z) Z = raw;
    out.support[i] = Math.pow(Math.max(f.np_cov[i], 0.05), 1 - eta) * Math.pow(Math.max(f.np_flat[i], 0.05), eta);
    out.zeta[i] = m.has_torso ? Math.exp(-Math.max(f.np_d[i] - m.d_min, 0) / P.lz) : 1;
    if (m.has_torso) {
      const tx_ = m.torso[0] - f.V[3 * i], ty_ = m.torso[1] - f.V[3 * i + 1], tz_ = m.torso[2] - f.V[3 * i + 2];
      out.pull[i] = fx * tx_ + fy * ty_ + fz * tz_ > 0 ? 1 : 0;
    }
  }
  let best = -1, bq = -1;
  for (let i = 0; i < n; i++) {
    if (!out.usable[i]) continue;
    out.phys[i] = Z > 0 ? clip01(out.raw[i] / Z) : 0;
    const q = out.g[i] * out.phys[i] * Math.max(out.support[i], 0.05) * out.zeta[i];
    out.Q[i] = q;
    if (q > bq) { bq = q; best = i; }
  }
  out.Z = Z; out.best = best; out.bestQ = bq;
  return out;
}
export function turbo(x) {
  x = 0.08 + 0.84 * clip01(x);
  const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [clip01(r), clip01(g), clip01(b)];
}
export function mapValue(name, T, f, i, NP = null) {
  if (name.startsWith('np_')) {
    if (!NP) return null;
    const can = f.np_valid[i] > 0 && NP.e[i] > 1e-9;
    switch (name) {
      case 'np_Q': return NP.usable[i] ? 1 - (NP.bestQ > 0 ? NP.Q[i] / NP.bestQ : 0) : null;
      case 'np_g': return can ? 1 - NP.g[i] : null;
      case 'np_clear': return can ? NP.e_clear[i] : null;
      case 'np_appr': return can ? NP.e_appr[i] : null;
      case 'np_phys': return NP.usable[i] ? 1 - NP.phys[i] : null;
      case 'np_support': return can ? 1 - clip01(NP.support[i]) : null;
      case 'np_zeta': return 1 - NP.zeta[i];
      default: return null;
    }
  }
  if (name === 'Q_np') return f.np_usable[i] ? 1 - f.np_Q[i] / NP_MAX(f) : null;
  if (!f.ok[i]) return null;
  switch (name) {
    case 'e_cone': case 'e_span': case 'e_clear': case 'e_mat': case 'e_edge': return T[name][i];
    case 'g': return 1 - T.g[i];
    case 'phys': return T.usable[i] ? 1 - T.phys[i] : null;
    case 'A': return 1 - clip01(T.A[i]);
    case 'omega': return T.usable[i] ? 1 - T.omega[i] : null;
    case 'Q': return T.usable[i] ? 1 - (T.bestQ > 0 ? T.Q[i] / T.bestQ : 0) : null;
    default: return null;
  }
}
const _npmax = new WeakMap();
function NP_MAX(f) {
  if (!_npmax.has(f)) { let mx = 1e-9; for (let i = 0; i < f.n; i++) if (f.np_usable[i] && f.np_Q[i] > mx) mx = f.np_Q[i]; _npmax.set(f, mx); }
  return _npmax.get(f);
}
