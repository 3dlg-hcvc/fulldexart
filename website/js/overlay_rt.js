const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const ease = (x) => { x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10); };
function envelope(t, tin, tout, fin = 0.35, fout = 0.3) {
  if (t < tin || (tout != null && t > tout + fout)) return 0;
  const a = ease((t - tin) / fin);
  const b = tout == null ? 1 : 1 - ease((t - tout) / fout);
  return Math.min(a, b);
}
function mathify(s) {
  const k = window.katex;
  return String(s).replace(/\$([^$]+)\$/g, (_, m) => (k ? k.renderToString(m, { throwOnError: false }) : m));
}
const keyed = (keys, t) => {
  if (t <= keys[0][0]) return keys[0][1];
  for (let k = 1; k < keys.length; k++) {
    const [t0, v0] = keys[k - 1], [t1, v1] = keys[k];
    if (t <= t1) { const u = clamp((t - t0) / Math.max(t1 - t0, 1e-6)); const e = u * u * (3 - 2 * u); return v0 + (v1 - v0) * e; }
  }
  return keys[keys.length - 1][1];
};
export class Overlay {
  constructor(root, spec, anchorAt) {
    this.root = root; this.spec = spec; this.anchorAt = anchorAt;
    root.innerHTML = '';
    this.items = (spec.items || []).map((it) => this._build(it));
  }
  _build(it) {
    const st = this.root;
    if (it.type === 'segments') {
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('class', 'leader');
      svg.innerHTML = it.pairs.map((_, k) => `<g data-k="${k}"><line class="cs" stroke="#fff" stroke-linecap="round"/><line class="cl" stroke-linecap="round"/>`
        + `<circle class="d0" fill="#fff"/><circle class="d1" fill="#fff"/>` + (it.arrow ? '<path class="ah" stroke="#fff" stroke-linejoin="round"/>' : '') + '</g>').join('');
      st.appendChild(svg);
      return { it, svg, seg: true };
    }
    const d = document.createElement('div'); d.className = 'item ' + (it.type || 'term') + ' ' + (it.cls || '');
    if (it.type === 'colorbar') {
      d.innerHTML = `<span>${it.labels ? it.labels[0] : 'good'}</span><div class="bar" style="background:${it.gradient || 'linear-gradient(90deg,#3e4cc4,#2fa7f4,#2fe0b0,#a8f04c,#f6c63a,#f26b22,#b8261b)'}"></div><span>${it.labels ? it.labels[1] : 'poor'}</span>`;
    } else if (it.type === 'html') { d.innerHTML = it.html || ''; if (it.width) d.style.width = it.width + 'px'; }
    else d.innerHTML = mathify(it.text || '');
    if (it.type === 'html') d.querySelectorAll('.math').forEach((m) => { m.innerHTML = mathify(m.textContent); });
    st.appendChild(d);
    let svg = null;
    if (it.leader) {
      svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('class', 'leader');
      svg.innerHTML = '<path class="case" fill="none" stroke="#fff" stroke-width="7" stroke-linejoin="round" stroke-linecap="round"/>'
        + '<path class="ln" fill="none" stroke="#1b2230" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>'
        + '<circle class="dot" r="7" fill="#1b2230" stroke="#fff" stroke-width="3"/>';
      st.insertBefore(svg, d);
    }
    return { it, d, svg };
  }
  _segments(it, svg, t) {
    const a = envelope(t, it.in ?? 0, it.out ?? null, it.fin ?? 0.35, it.fout ?? 0.3);
    svg.style.opacity = String(a); svg.style.display = a <= 0.001 ? 'none' : '';
    if (a <= 0.001) return;
    const w = it.width || 3.5, col = it.color || '#1b2230', hcol = it.highlight_color || '#6a3fc4';
    svg.querySelectorAll('g').forEach((g) => {
      const k = Number(g.dataset.k); const [na, nb] = it.pairs[k];
      const A = this.anchorAt(na, t), B = this.anchorAt(nb, t);
      const ap = envelope(t, (it.in ?? 0) + k * (it.stagger ?? 0.06), null, 0.25);
      const hl = it.highlight != null && k === it.highlight && t >= (it.highlight_at ?? 1e9);
      const em = (it.emph || []).includes(k) && t >= (it.emph_at ?? 1e9);
      let dim = 1;
      if (it.emph && t >= (it.emph_at ?? 1e9) && !em) dim = it.dim ?? 0.25;
      if (it.highlight != null && t >= (it.highlight_at ?? 1e9) && !hl) dim = Math.min(dim, em ? (it.dim_emph ?? 0.45) : (it.dim ?? 0.25));
      if (it.alpha) dim *= it.alpha[k];
      if (!A || !B || ap <= 0) { g.style.display = 'none'; return; }
      g.style.display = ''; g.style.opacity = String(ap * dim);
      const ww = hl ? w * 1.9 : em ? w * 1.35 : w;
      let Bl = B;
      if (it.arrow) {
        const dx = B[0] - A[0], dy = B[1] - A[1], dl = Math.hypot(dx, dy) || 1, ux = dx / dl, uy = dy / dl;
        const L = it.arrow_len || (4.2 * ww + 10), W = it.arrow_w || (1.9 * ww + 6);
        Bl = [B[0] - ux * L * 0.75, B[1] - uy * L * 0.75];
        const bx = B[0] - ux * L, by = B[1] - uy * L;
        const ah = g.querySelector('.ah');
        ah.setAttribute('d', `M${B[0]},${B[1]} L${bx - uy * W},${by + ux * W} L${bx + uy * W},${by - ux * W} Z`);
        ah.setAttribute('fill', hl ? hcol : col); ah.setAttribute('stroke-width', 3);
      }
      for (const [cls, sw, c] of [['cs', ww + 4, '#fff'], ['cl', ww, hl ? hcol : col]]) {
        const l = g.querySelector('.' + cls); l.setAttribute('x1', A[0]); l.setAttribute('y1', A[1]); l.setAttribute('x2', Bl[0]); l.setAttribute('y2', Bl[1]);
        l.setAttribute('stroke-width', sw); if (cls === 'cl') l.setAttribute('stroke', c);
      }
      const r = (hl ? 1.7 : em ? 1.3 : 1) * (it.dot || 5.5);
      for (const [cls, P] of [['d0', A], ['d1', B]]) {
        const c = g.querySelector('.' + cls); c.setAttribute('cx', P[0]); c.setAttribute('cy', P[1]); c.setAttribute('r', it.arrow && cls === 'd1' ? 0 : r);
        c.setAttribute('fill', hl ? hcol : col); c.setAttribute('stroke', '#fff'); c.setAttribute('stroke-width', 2);
      }
    });
  }
  seek(t) {
    for (const { it, d, svg, seg } of this.items) {
      if (seg) { this._segments(it, svg, t); continue; }
      const a = envelope(t, it.in ?? 0, it.out ?? null, it.fin ?? 0.35, it.fout ?? 0.3);
      d.style.opacity = String(a); d.style.display = a <= 0.001 ? 'none' : '';
      if (svg) { svg.style.opacity = String(a); svg.style.display = a <= 0.001 ? 'none' : ''; }
      if (it.count) for (const [sel, c] of Object.entries(it.count)) {
        const e = d.querySelector(sel); if (!e) continue;
        const u = clamp((t - c[2]) / (c[3] - c[2])); const v = c[0] + (c[1] - c[0]) * (1 - Math.pow(1 - u, 3));
        e.textContent = v.toLocaleString('en-US', { minimumFractionDigits: c[4] || 0, maximumFractionDigits: c[4] || 0 }) + (c[5] || '');
      }
      if (it.growk) for (const [sel, keys] of Object.entries(it.growk)) { const e = d.querySelector(sel); if (e) e.style.width = (100 * keyed(keys, t)) + '%'; }
      if (it.dashk) for (const [sel, keys] of Object.entries(it.dashk)) d.querySelectorAll(sel).forEach((e) => { e.style.strokeDashoffset = String(keyed(keys, t)); });
      if (it.opk) for (const [sel, keys] of Object.entries(it.opk)) d.querySelectorAll(sel).forEach((e) => { e.style.opacity = String(keyed(keys, t)); });
      if (it.rotk) for (const [sel, keys] of Object.entries(it.rotk)) d.querySelectorAll(sel).forEach((e) => { e.style.transform = `rotate(${keyed(keys, t)}deg)`; });
      if (it.leftk) for (const [sel, keys] of Object.entries(it.leftk)) { const e = d.querySelector(sel); if (e) e.style.left = keyed(keys, t) + 'px'; }
      if (it.countk) for (const [sel, c] of Object.entries(it.countk)) {
        const e = d.querySelector(sel); if (!e) continue;
        e.textContent = keyed(c.keys, t).toLocaleString('en-US', { minimumFractionDigits: c.dec || 0, maximumFractionDigits: c.dec || 0 }) + (c.suffix || '');
      }
      if (it.grow) for (const [sel, g] of Object.entries(it.grow)) {
        const e = d.querySelector(sel); if (!e) continue;
        const u = clamp((t - g[1]) / (g[2] - g[1])); e.style.width = (100 * g[0] * (1 - Math.pow(1 - u, 3))) + '%';
      }
      if (a <= 0.001) continue;
      const p = typeof it.at === 'string' && it.at.startsWith('anchor:') ? this.anchorAt(it.at.slice(7), t) : it.at;
      const off = it.offset || [0, 0];
      let x, y;
      if (it.box_at) { x = it.box_at[0]; y = it.box_at[1]; } else if (p) { x = p[0] + off[0]; y = p[1] + off[1]; } else { x = 100; y = 100; }
      const w = d.offsetWidth, h = d.offsetHeight;
      const al = it.align || 'center';
      let left = al === 'left' ? x : al === 'right' ? x - w : x - w / 2;
      let top = al === 'top-left' ? y : y - h / 2;
      if (al === 'top-left') left = x;
      left = Math.max(8, Math.min(1920 - w - 8, left)); top = Math.max(8, Math.min(1080 - h - 8, top));
      d.style.left = `${left}px`; d.style.top = `${top + (1 - a) * 14}px`;
      if (svg && p && typeof it.at === 'string') {
        const ax = p[0], ay = p[1];
        const by = top + h / 2;
        const sx = ax < left ? left : ax > left + w ? left + w : null;
        const path = sx != null ? `M ${sx} ${by} H ${ax} V ${ay}` : `M ${ax} ${ay < top ? top : top + h} V ${ay}`;
        svg.querySelector('.case').setAttribute('d', path); svg.querySelector('.ln').setAttribute('d', path);
        const dot = svg.querySelector('.dot'); dot.setAttribute('cx', ax); dot.setAttribute('cy', ay);
      }
    }
  }
}
