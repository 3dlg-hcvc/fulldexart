import { asset } from './assets.js?v=r1211225207';
const BYTES = new Map(); const BYTES_MAX = 8;
async function inflate(res) {
  const buf = await res.arrayBuffer();
  const u = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (u[0] !== 0x1f || u[1] !== 0x8b) return buf;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
export function bytes(url) {
  let p = BYTES.get(url);
  if (p) { BYTES.delete(url); BYTES.set(url, p); return p; }
  p = fetch(asset(url), { cache: 'no-cache' }).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return inflate(r); });
  p.catch(() => BYTES.delete(url));
  BYTES.set(url, p);
  while (BYTES.size > BYTES_MAX) BYTES.delete(BYTES.keys().next().value);
  return p;
}
