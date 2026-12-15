import { SITE } from './config.js?v=r1214215714';
const HEAVY = /\.(mp4|webm|bin|gz)$/i;
const LOCAL = ['127.0.0.1', 'localhost', '[::1]', ''].includes(location.hostname);
const Q = new URLSearchParams(location.search).get('assets') || '';
export const ASSET_BASE = LOCAL ? (Q === 'hf' ? SITE.assets : /^https?:\/\//.test(Q) ? Q.replace(/\/?$/, '/') : '') : SITE.assets;
export const asset = (path) => (ASSET_BASE && HEAVY.test(path.split('?')[0]) ? ASSET_BASE + path.replace(/^\.?\//, '') : path);
