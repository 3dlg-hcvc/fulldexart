import { linkButtons } from './chrome.js?v=r1211222721';
import { SITE } from './config.js?v=r1211222721';
import { asset } from './assets.js?v=r1211222721';
const $ = (s) => document.querySelector(s);
linkButtons($('#links'));
$('#authors').innerHTML = SITE.authors.map((a, k) => {
  const nm = a.url ? `<a href="${a.url}" target="_blank" rel="noopener">${a.name}</a>` : a.name;
  return `<span class="au">${nm}<sup>${a.aff}</sup>${k < SITE.authors.length - 1 ? ',' : ''}</span>`;
}).join(' ');
const FORCED = (new URLSearchParams(location.search).get('layout') || '').toUpperCase();
const WIDE = matchMedia('(min-aspect-ratio: 17 / 10)');
const STACKED = matchMedia('(max-width: 1080px), (max-aspect-ratio: 5 / 4)');
function fit() {
  const root = document.body, first = $('.first'), head = $('.head'), abs = $('#abstract'), cards = $('.cards');
  const layout = ['S', 'W', 'H'].includes(FORCED) ? FORCED : 'H';
  root.dataset.layout = layout; root.style.removeProperty('--aw');
  if (STACKED.matches) { window.__fit = { layout: 'stacked' }; return; }
  const H = (e) => e.getBoundingClientRect().height;
  if (layout === 'H') {
    const cs = getComputedStyle(first);
    const W = first.getBoundingClientRect().width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    let lo = 0.22 * W, hi = 0.45 * W;
    for (let k = 0; k < 20; k++) { const w = (lo + hi) / 2; root.style.setProperty('--aw', w.toFixed(1) + 'px'); if (H(abs) > H(cards)) lo = w; else hi = w; }
    root.style.setProperty('--aw', hi.toFixed(1) + 'px');
  }
  window.__fit = { layout, head: Math.round(H(head)), abstract: Math.round(H(abs)), cards: Math.round(H(cards)), fs: getComputedStyle(abs).fontSize };
}
let raf = 0;
addEventListener('resize', () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(fit); });
STACKED.addEventListener('change', fit); WIDE.addEventListener('change', fit);
if (document.fonts) document.fonts.ready.then(fit);
fit();
document.body.classList.add('ready');
$('#bibtex').textContent = SITE.bibtex;
$('#copy').addEventListener('click', async () => {
  const b = $('#copy');
  try { await navigator.clipboard.writeText(SITE.bibtex); }
  catch {
    const r = document.createRange(); r.selectNodeContents($('#bibtex')); const s = getSelection(); s.removeAllRanges(); s.addRange(r);
    try { document.execCommand('copy'); } catch {   }
  }
  b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1600);
});
const io = new IntersectionObserver((ents) => {
  for (const e of ents) { if (e.isIntersecting) { e.target.preload = 'auto'; e.target.play().catch(() => {}); } else e.target.pause(); }
}, { threshold: 0.35 });
document.querySelectorAll('.card video').forEach((v) => { const u = asset(v.getAttribute('src')); if (u !== v.getAttribute('src')) v.src = u; io.observe(v); });
window.LANDING = true;
