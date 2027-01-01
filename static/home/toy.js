/* The home page: today's things from the six projects, lying in a box of sand. The drawing itself is in box.js. */
const { toybox } = await import(new URL('box.js' + new URL(import.meta.url).search, import.meta.url)); // same ?v= as this file, so the two always belong together
const $ = s => document.querySelector(s), root = document.documentElement, canvas = $('#box'), ask = new URLSearchParams(location.search);
const phone = () => innerWidth <= 760, small = phone() && innerWidth * devicePixelRatio < 1000, tag = phone() ? '-s' : '';
const SITE = location.hostname === 'sandboxes.live' ? '' : 'https://sandboxes.live', DIR = new URL('.', import.meta.url).href;
document.querySelectorAll('nav a[href^="/"]').forEach(a => a.href = SITE + a.getAttribute('href'));
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const picture = async src => { const i = new Image(); i.crossOrigin = 'anonymous'; i.src = src; try { await i.decode(); return i; } catch { return null; } };
const wait = fetch('/home.json').then(r => r.ok ? r.json() : null).catch(() => null), mapsReady = picture(DIR + 'maps.webp');
const T = await wait, day = T ? T.day || T.date : new Date().toISOString().slice(0, 10);
const say = (d, o) => new Date(d + 'T12:00Z').toLocaleDateString('en-GB', { timeZone: 'UTC', ...o });
$('time').textContent = say(day, phone() ? { day: 'numeric', month: 'long' } : { weekday: 'long', day: 'numeric', month: 'long' }); $('time').dateTime = day;
const rnd = (() => { let a = [...day].reduce((h, c) => Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0, 2166136261); return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; })();

/* the six things and the rake. Width in desk pixels, place, turn, and the side the sand blew over */
const S = Math.PI / 180;
const things = [
  { k: 'news',   w: 250, ratio: 1.4131, thick: .035,  at: [.140, .288], ph: [.195, .545], pw: 112, r: -9,  drift: [104, .66] },
  { k: 'genbox', w: 420, ratio: .7403,  thick: .19,  at: [.408, .350], ph: [.475, .205], pw: 244, r: -9.5, drift: [58, 2] },
  { k: 'comic',  w: 404, ratio: .7365,  thick: .045,  at: [.795, .270], ph: [.675, .515], pw: 178, r: 6,   drift: [112, .33] },
  { k: 'blog',   w: 222, ratio: 1.3448, thick: .085,  at: [.158, .775], ph: [.170, .838], pw: 92,  r: -6,  drift: [50, .60] },
  { k: 'solver', w: 322, ratio: .7431,  thick: .055,  at: [.462, .800], ph: [.545, .752], pw: 142, r: -8,  drift: [62, .42] },
  { k: 'traide', w: 268, ratio: .453,   thick: .008, at: [.715, .690], ph: [.560, .918], pw: 146, r: 13, pr: 5,  drift: [66, .36] },
  { k: 'rake',   w: 118, ratio: 1.9698, thick: .20,   at: [.892, .690], ph: [.885, .815], pw: 46,  r: 33,  drift: [95, .90] }];
const FILE = { genbox: 'tv', solver: 'slate', traide: 'ticket' };

/* the sky and the sun: [hour, where it comes from (degrees, 0 = right, clockwise), how high, sun, sky, screen, ink] */
const DAY = [
  [4.6,  190, 18, [0, 0, 0],          [.105, .143, .230], .20, 1],
  [5.7,  192, 18, [.330, .215, .170], [.150, .165, .240], .16, 1],
  [6.5,  194, 19, [.600, .455, .350], [.180, .200, .275], .10, 0],
  [8,    197, 25, [.720, .660, .560], [.215, .265, .345], 0, 0],
  [13,   232, 47, [.720, .665, .570], [.330, .315, .300], 0, 0],
  [16.5, 300, 38, [.740, .610, .430], [.320, .285, .255], 0, 0],
  [18.4, 334, 24, [.880, .520, .215], [.265, .228, .215], 0, 0],
  [19.4, 342, 19, [.560, .270, .085], [.180, .172, .205], .30, 1],
  [20.4, 346, 17, [0, 0, 0],          [.125, .148, .205], .70, 1],
  [22.5, 346, 17, [0, 0, 0],          [.108, .134, .190], 1, 1],
  [24.5, 346, 17, [0, 0, 0],          [.102, .136, .215], .75, 1],
  [26.5, 346, 17, [0, 0, 0],          [.090, .128, .215], .22, 1],
  [28.6, 346, 17, [0, 0, 0],          [.105, .143, .230], .20, 1]];
const LANTERN = [[18.9, 0], [20.1, 1], [23, 1], [24.6, 0]], MOON = [[22.9, 0], [24.6, 1], [28, 1], [30.2, 0]]; // one comes up while the other goes, so it is never dull
const mix = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t);
const along = (K, h) => { if (h <= K[0][0]) return K[0][1]; for (let i = 1; i < K.length; i++) if (h < K[i][0]) return mix(K[i - 1][1], K[i][1], ease((h - K[i - 1][0]) / (K[i][0] - K[i - 1][0]))); return K.at(-1)[1]; };
let hourNow = null; const fixed = ask.get('hour');
const clock = () => { if (hourNow != null) return hourNow; if (fixed != null && fixed !== '') return ((+fixed % 24) + 24) % 24; const d = new Date(); return d.getHours() + d.getMinutes() / 60 + d.getSeconds() / 3600; };
function light() {
  const h = clock(), g = h < 4.6 ? h + 24 : h; let i = 0; while (i < DAY.length - 2 && g >= DAY[i + 1][0]) i++; const a = DAY[i], b = DAY[i + 1], t = (g - a[0]) / (b[0] - a[0]), v3 = q => a[q].map((v, n) => mix(v, b[q][n], t));
  const [x0, y0, x1, y1] = inner(), D = Math.hypot(x1 - x0, y1 - y0), from = (az, el) => [Math.cos(az * S) * Math.cos(el * S), Math.sin(az * S) * Math.cos(el * S), Math.sin(el * S), 0], night = Math.max(along(LANTERN, g), 0), moon = along(MOON, h < 6.3 ? h + 24 : h);
  const lights = [ // two of the three are up at any time
    { lamp: from(mix(a[1], b[1], t), mix(a[2], b[2], t)), key: v3(3), soft: .045 },
    { lamp: [x1 + D * .05, y1 + D * .09, D * .17, 1], key: [1.45, .70, .215].map(v => v * night), soft: .11 },
    { lamp: from(222, 38), key: [.180, .262, .415].map(v => v * moon), soft: .045 }].sort((p, q) => q.key[1] - p.key[1]);
  const [p, q] = lights; return { lamp: p.lamp, key: p.key, lamp2: q.lamp, key2: q.key, soft: [p.soft, q.soft], reach: [D * .27, D * .27], amb: v3(4), glow: [.13, .80, .46].map(v => v * mix(a[5], b[5], t)), ink: mix(a[6], b[6], t) };
}
const inner = () => { const s = getComputedStyle(root), h = $('header').offsetHeight + 9, n = $('nav').offsetHeight + 9, w = phone() ? 15 : 34; return [w, h, innerWidth - w, innerHeight - n]; };
let edge = null; const innerNow = () => edge || (edge = inner());

/* ---------- printing today's things ---------- */
const wrap = (c, text, x, y, width, lh, max = 99) => { let row = '', n = 0; for (const w of text.split(' ')) { if (row && c.measureText(row + ' ' + w).width > width) { if (++n === max) { c.fillText(row.replace(/[,;:.]?$/, '…'), x, y); return y + lh; } c.fillText(row, x, y); y += lh; row = w; } else row = row ? row + ' ' + w : w; } c.fillText(row, x, y); return y + lh; };
const lines = (c, text, width) => { let row = '', n = 1; for (const w of text.split(' ')) { if (row && c.measureText(row + ' ' + w).width > width) { n++; row = w; } else row = row ? row + ' ' + w : w; } return n; };
const fit = (c, text, width, rows, font, hi, lo) => { let z = hi; for (; z > lo; z -= 2) { c.font = font.replace('$', z); if (lines(c, text, width) <= rows && Math.max(...text.split(' ').map(w => c.measureText(w).width)) <= width) break; } c.font = font.replace('$', z); return z; };
const cover = (c, im, x, y, w, h, sx = 0, sy = 0, sw = im.width, sh = im.height) => { const s = Math.max(w / sw, h / sh), a = w / s, b = h / s; c.drawImage(im, sx + (sw - a) / 2, sy + (sh - b) * .3, a, b, x, y, w, h); };
/* every thing is painted in units of a thousandth of its width */
async function news(c, H) {
  await Promise.all(['20px Masthead', '700 20px Std', '400 20px Std'].map(f => document.fonts.load(f))); const from = T.news.small || T.news.image, shot = from && await picture(SITE + from);
  c.beginPath(); c.moveTo(20, 26); c.lineTo(650, 26); c.lineTo(655, 215); c.lineTo(905, 385); c.lineTo(905, 1330); c.lineTo(860, 1352); c.lineTo(20, 1365); c.clip(); c.globalCompositeOperation = 'multiply';
  const x0 = 60, w = 820, ink = '#0d0b09'; c.fillStyle = ink; c.font = '112px Masthead'; c.fillText('Tomorrow', x0 - 4, 132); c.fillText('News', x0 - 4, 232);
  c.font = '700 33px Std'; const d = new Date(Date.parse(T.news.date) + 864e5).toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long', timeZone: 'UTC' }); c.fillText(d, x0 + 262, 196); c.fillText('a day early', x0 + 262, 232); c.fillRect(x0, 256, 640, 5);
  const z = fit(c, T.news.title, 700, 4, '700 $px Std', 104, 62); let y = wrap(c, T.news.title, x0, 262 + z, 700, z * 1.0, 5) - z + 26;
  const ph = Math.max(250, Math.min(430, 1040 - y)); if (shot) { c.save(); c.filter = 'grayscale(1) contrast(1.12)'; cover(c, shot, x0, y, w, ph); c.restore(); y += ph + 44; } else y += 20;
  const fs = shot ? 33 : 47, lh = fs + 5; if (!shot) y += 24; c.font = `400 ${fs}px Std`; c.fillStyle = '#1d1a16'; const cw = 395, rows = Math.floor((1330 - y) / lh), words = [T.news.text, ...T.news.more].join('  '); let col = 0, row = '', n = 0; for (const q of words.split(' ')) { if (c.measureText(row + ' ' + q).width > cw) { c.fillText(row, x0 + col * (cw + 30), y + n * lh); row = q; if (++n >= rows) { n = 0; if (++col > 1) break; } } else row = row ? row + ' ' + q : q; }
}
async function genbox(c, H) {
  await document.fonts.load('700 20px Read'); const X0 = 88, Y0 = 82, W = 620, HH = 520, k = 1.4, v = new OffscreenCanvas(W * k, HH * k), g = v.getContext('2d', { willReadFrequently: true }); g.scale(k, k); g.fillStyle = '#fff'; g.fillRect(0, 0, W, HH); g.fillStyle = '#020a06';
  const t = T.genbox.title.replace(/^the /i, ''), z = fit(g, t, 470, 5, '700 $px Read', 78, 46), n = lines(g, t, 470); g.textBaseline = 'alphabetic'; let y = Math.max(96, (HH - n * z * 1.02 - 110) / 2 + z * .9); y = wrap(g, t, 78, y, 470, z * 1.02, 6); const q0 = phone() ? 40 : 30, y0 = y - z + 21 + q0; g.font = `700 ${q0}px Read`; wrap(g, T.genbox.text, 78, y0, 470, q0 * 1.17, Math.max(1, Math.floor((HH - 60 - y0) / (q0 * 1.17)) + 1));
  for (let q = 0; q < HH; q += 5) { g.fillStyle = 'rgba(8,30,22,.07)'; g.fillRect(0, q, W, 2); }
  // the glass is curved, so the picture bulges with it
  const a = g.getImageData(0, 0, v.width, v.height), b = new ImageData(v.width, v.height), A = new Uint32Array(a.data.buffer), B = new Uint32Array(b.data.buffer), w = v.width, h = v.height; for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const u = i / w * 2 - 1, q = j / h * 2 - 1, r = 1 + .055 * (u * u + q * q) + .02 * u * u * q * q, x = Math.round((u * r * .5 + .5) * w), yy = Math.round((q * r * .5 + .5) * h); B[j * w + i] = x < 0 || yy < 0 || x >= w || yy >= h ? 0xffffffff : A[yy * w + x]; }
  g.putImageData(b, 0, 0); c.globalCompositeOperation = 'multiply'; c.beginPath(); c.roundRect(X0 + 6, Y0 + 6, W - 12, HH - 12, 60); c.clip(); c.drawImage(v, X0, Y0, W, HH);
}
async function comic(c, H) {
  const t = T.comic; await document.fonts.load('20px Toy'); await document.fonts.load('700 20px Read'); const strip = t.strip && await picture(SITE + t.strip), one = !strip && t.image && await picture(SITE + t.image), m = 9;
  const cell = (i, x, y, w, h) => { c.fillStyle = '#1b1714'; c.fillRect(x, y, w, h); cover(c, strip, x + 3, y + 3, w - 6, h - 6, i % 3 * strip.width / 3, (i / 3 | 0) * strip.height / 2, strip.width / 3, strip.height / 2); };
  const L = 62, R = 526, w = 410, top = 38, h = 655, half = w / 2 - m / 2; c.globalAlpha = .93;
  if (strip) { cell(0, L, top, w, 268); cell(1, L, top + 268 + m, half, h - 268 - m); cell(2, L + w / 2 + m / 2, top + 268 + m, half, h - 268 - m); cell(3, R, top, half, 300); cell(4, R + w / 2 + m / 2, top, half, 300); cell(5, R, top + 300 + m, w, h - 300 - m); }
  c.globalAlpha = 1; const s = t.title.toUpperCase(), z = fit(c, s, w - 36, 2, '$px Toy', 58, 26), n = lines(c, s, w - 36), under = top + n * z * 1.02 + 24; c.fillStyle = '#1b1714'; c.fillRect(L, top, w, under - top); c.fillStyle = '#ffd94a'; c.fillRect(L + 3, top + 3, w - 6, under - top - 6); c.fillStyle = '#1b1714'; wrap(c, s, L + 17, top + z * .92 + 6, w - 30, z * 1.02, 2);
  if (strip) return; // no strip that day: the story in words on the left page, its first picture on the right one
  c.font = '700 31px Read'; wrap(c, t.text || '', L + 6, under + 48, w - 20, 40, Math.floor((top + h - under - 30) / 40));
  if (one) { c.fillStyle = '#1b1714'; c.fillRect(R, top, w, 330); cover(c, one, R + 3, top + 3, w - 6, 324); } if (t.teaser) { c.fillStyle = '#1b1714'; c.font = '34px Toy'; wrap(c, t.teaser.replace(/\s*[\u2013\u2014]\s*/g, ', '), R + 4, one ? top + 384 : top + 40, w - 10, 42, 6); }
}
/* research titles run long, the label only has room for the first half */
const short = t => { t = t.replace(/\s*\([^)]*\)/g, ''); if (t.length < 58) return t; const cut = [...t.matchAll(/ (for|with|via|in|through|using|by|from|under) |: |, /g)].map(m => m.index).filter(i => i > 18 && i < 60).pop(); return cut ? t.slice(0, cut) : t; };
async function blog(c, H) { await document.fonts.load('20px Pen'); c.globalCompositeOperation = 'multiply'; const w = 590, t = short(T.blog.title), z = fit(c, t, w, 4, '$px Pen', 104, 50), n = Math.min(6, lines(c, t, w)); c.fillStyle = '#0c1a4d'; wrap(c, t, 236, 224 + (398 - n * z * .92) / 2 + z * .72, w, z * .92, 6); }
async function solver(c, H) {
  await document.fonts.load('20px Pen'); c.fillStyle = '#fbfcf6'; c.globalAlpha = 1; fit(c, T.solver.title, 740, 1, '$px Pen', 100, 50); c.fillText(T.solver.title, 132, 192); c.globalAlpha = 1; c.font = `${phone() ? 80 : 60}px Pen`; c.fillText('how close it thinks it is', 132, phone() ? 268 : 256);
  const s = (T.solver.series || []).filter(v => v != null); if (s.length < 2) return; const hi = Math.max(...s) * 1.25 || 1, X0 = 150, X1 = 868, Y0 = 612, Y1 = 290; const chalk = (pts, col, w) => { c.lineCap = 'round'; for (let k = 0; k < 4; k++) { c.strokeStyle = col; c.globalAlpha = .42; c.lineWidth = w * (.6 + .3 * k % 1); c.beginPath(); pts.forEach(([x, y], q) => c[q ? 'lineTo' : 'moveTo'](x + Math.random() * 4 - 2, y + Math.random() * 4 - 2)); c.stroke(); } c.globalAlpha = 1; };
  chalk([[X0, Y1], [X0, Y0], [X1, Y0]], '#dfe5df', 5); chalk(s.map((v, q) => [X0 + (X1 - X0) * q / (s.length - 1), Y0 - (Y0 - Y1) * v / hi]), '#ffd257', 8);
  c.globalCompositeOperation = 'destination-out'; c.globalAlpha = 1; // chalk is grainy
  c.globalCompositeOperation = 'source-atop'; for (let q = 0; q < 2600; q++) { c.fillStyle = 'rgba(52,60,66,.55)'; c.fillRect(120 + Math.random() * 760, 110 + Math.random() * 520, 2.4, 2.4); }
}
const result = () => { const p = T?.traide?.pct; return typeof p === 'number' ? (p > 0 ? '+' : p < 0 ? '\u2212' : '') + Math.abs(p).toFixed(2) + '%' : ''; }; // the real one, also when it's a minus
async function traide(c, H) {
  await document.fonts.load('20px Toy'); c.globalCompositeOperation = 'multiply'; const n = T.traide.line || [], line = n.length > 1 && result(); c.fillStyle = '#04160f'; c.font = '104px Toy'; c.fillText('trAIde', 58, 134); await document.fonts.load('700 38px Read');
  if (line) { c.font = `700 ${phone() ? 62 : 40}px Read`; c.fillText(`my agent, last ${T.traide.days} days`, 62, phone() ? 204 : 188); c.textAlign = 'right'; c.font = `${phone() ? 88 : 80}px Toy`; c.fillText(line, 784, 130); c.textAlign = 'left'; }
  if (line) { c.strokeStyle = '#04160f'; c.lineWidth = 9; c.lineJoin = c.lineCap = 'round'; c.beginPath(); n.forEach((v, i) => c[i ? 'lineTo' : 'moveTo'](64 + 720 * i / (n.length - 1), 402 - (phone() ? 160 : 180) * v)); c.stroke(); c.globalAlpha = .16; c.lineTo(784, 412); c.lineTo(64, 412); c.fill(); c.globalAlpha = 1; }
  c.save(); c.translate(916, 226); c.rotate(-Math.PI / 2); c.textAlign = 'center'; c.font = '52px Toy'; c.fillText('admit one', 0, 18); c.restore();
}
const paintOf = { news, genbox, comic, blog, solver, traide };

/* ---------- where everything lies ---------- */
const base = things.map(t => ({ ...t, r: t.r * S, drift: [t.drift[0] * S, t.drift[1]] })), jit = things.map(() => [rnd() - .5, rnd() - .5, rnd() - .5]);
let unit = 1; const shown = things.map(() => false);
function arrange() {
  edge = inner(); const [x0, y0, x1, y1] = edge, w = x1 - x0, h = y1 - y0, ph = phone(); unit = ph ? Math.min(w / 345, h / 556, 1.3) : Math.min(1.45, w / 1372, h / 760);
  things.forEach((t, i) => { const b = base[i], p = ph ? b.ph : b.at, wd = (ph ? b.pw : b.w) * unit, X = ph ? w : Math.min(w, h * 2.35), ox = x0 + (w - X) / 2; Object.assign(t, { w: wd, h: wd * b.ratio, x: ox + X * p[0] + jit[i][0] * 10 * unit, y: y0 + h * p[1] + jit[i][1] * 8 * unit, r: (ph && b.pr ? b.pr * S : b.r) + jit[i][2] * .05, z: 0, s: 1, drift: b.drift, dust: 1, rest: 0 }); [t.x, t.y] = keepIn(t, t.x, t.y); t.home = { r: t.r }; });
  box && box.order.sort((a, b) => a - b);
}
const lampNow = () => { const l = light(); root.style.setProperty('--ink', l.ink > .5 ? '#f3ead6' : '#14305c'); return l; };
const mapsImage = await mapsReady;
let box = !ask.has('flat') && mapsImage && await toybox(canvas, { things: things.map((t, i) => t), maps: mapsImage, detail: phone() ? small ? 512 : 640 : devicePixelRatio > 1.2 || innerWidth > 1600 ? 1024 : 768, inner: innerNow, light, frameH: phone() ? 13 : 24, wall: phone() ? 5 : 9, grain: phone() ? 330 : 440, tine: () => phone() ? 8.5 : 13 * Math.max(.8, unit), unit: () => phone() ? .66 : Math.max(.6, unit), settle: true, tick: now => tick(now), tooSlow: () => goFlat() });

const nameOf = k => $(`nav a[data-k=${k}]`) || document.createElement('a'), off = things.map(t => t.k !== 'rake' && !$(`nav a[data-k=${t.k}]`)); // trAIde can be switched off in the build
const links = things.slice(0, 6).map(t => { const n = nameOf(t.k), a = document.createElement('a'); a.className = 'thing'; a.draggable = false; a.href = n.href; a.innerHTML = '<span></span>'; const d = T && T[t.k]; a.firstChild.textContent = `${n.textContent}${d && d.title ? ': ' + d.title : t.k === 'traide' && result() ? `: my agent, last ${d.days} days, ${result()}` : ''}`; $('main').append(a); return a; });
const lay = () => links.forEach((a, i) => { const t = things[i]; a.style.cssText = off[i] ? 'display:none' : `left:${t.x - t.w / 2}px;top:${t.y - t.h / 2}px;width:${t.w}px;height:${t.h}px;transform:rotate(${t.r}rad);z-index:${box ? 2 + box.order.indexOf(i) : 2}`; });

/* the sand before anybody touched it: a bird walked through one corner, somewhere else every day */
const bird = []; function tracks() {
  const [x0, y0, x1, y1] = innerNow(), W = x1 - x0, H = y1 - y0, ph = phone(), u = ph ? .55 : Math.max(.8, unit), n = ph ? 7 : 11, bend = 40 + 40 * day.charCodeAt(9) % 40;
  const from = ph ? [x1 + 4, y0 + H * .69] : [x1 + 6, y0 + H * .80], to = ph ? [x0 + W * .74, y1 + 6] : [x0 + W * (.69 + .06 * jit[0][0]), y1 + 8]; bird.length = 0;
  for (let i = 0; i < n; i++) { const t = (i + .4) / n, a = Math.atan2(to[1] - from[1], to[0] - from[0]) + (.5 - t) * .8, s = i % 2 ? 1 : -1; bird.push([mix(from[0], to[0], t) + Math.cos(a + 1.57) * 8 * s * u, mix(from[1], to[1], t) + Math.sin(t * Math.PI) * bend * u * .5 + Math.sin(a + 1.57) * 8 * s * u, a + s * .14, u]); }
  bird.forEach(f => box.foot(...f));
}
const half = () => phone() ? 8.5 * 3 : 13 * Math.max(.8, unit) * 3.5;
function loops() { // someone played with the rake before you came
  const [x0, y0, x1, y1] = innerNow(), W = x1 - x0, H = y1 - y0, u = phone() ? .5 : unit, arc = (cx, cy, r, a0, a1, grow = 0) => { let p = null; const n = 46; for (let i = 0; i <= n; i++) { const a = mix(a0, a1, i / n), R = r + grow * i / n, q = [x0 + cx * W + Math.cos(a) * R, y0 + cy * H + Math.sin(a) * R]; if (p) box.rake(...p, ...q, half(), Math.min(1, i / 6, (n - i) / 6) * .85 + .1, phone() ? .8 : 1.15); p = q; } };
  const j = () => rnd() - .5; if (phone()) { arc(.93, .60, 60, 1.6, 4.4); arc(.05, .72, 62, -1.5, .9); return; }
  arc(.89 + j() * .03, .70 + j() * .05, (150 + j() * 30) * u, 2.6, 5.0, -20 * u); arc(.21 + j() * .03, .60 + j() * .04, (128 + j() * 26) * u, -2.9, .7, 26 * u); if (rnd() > .4) arc(.60 + j() * .06, .60 + j() * .08, (95 + j() * 20) * u, -.9, 1.7);
}
const seeds = [rnd(), rnd(), rnd(), rnd()];
function start() { arrange(); lay(); hide(); box.layout(seeds); loops(); tracks(); root.classList.add('on'); box.wake(2); }
const hide = () => things.forEach((t, i) => { if (!shown[i] && t.x > -9000) { t.wasAt = t.x; t.x = -99999; } }), show = i => { if (off[i]) return; shown[i] = true; if (things[i].wasAt != null) { things[i].x = things[i].wasAt; delete things[i].wasAt; } };
async function skins() {
  await Promise.all(things.map(async (t, i) => {
    const im = await picture(`${DIR}${FILE[t.k] || t.k}${tag}.webp`); if (!im) return; const Q = box ? box.detail : 640, v = new OffscreenCanvas(Q, Q), c = v.getContext('2d'); c.imageSmoothingQuality = 'high'; const H = 1000 * base[i].ratio, clean = () => { c.setTransform(1, 0, 0, 1, 0, 0); c.globalCompositeOperation = 'source-over'; c.clearRect(0, 0, Q, Q); c.drawImage(im, 0, 0, Q, Q); };
    const put = () => { if (box) { box.skin(i, v); show(i); box.wake(2); } else if (links[i]) { const e = links[i].querySelector('canvas') || links[i].appendChild(document.createElement('canvas')); e.width = e.height = Q; e.getContext('2d').drawImage(v, 0, 0); } };
    clean(); put(); if (T && T[t.k] && paintOf[t.k]) { c.save(); c.setTransform(Q / 1000, 0, 0, Q / H, 0, 0); try { await paintOf[t.k](c, H); } catch (e) { console.warn(t.k, e); } c.restore(); put(); }
  }));
}
const flatly = async () => { root.classList.add('flat'); root.classList.remove('on'); root.style.removeProperty('--ink'); arrange(); lay(); addEventListener('resize', () => { arrange(); lay(); }); await skins(); root.classList.add('done'); };
const goFlat = () => { box = null; flatly(); };

/* ---------- hands ---------- */
let held = null, last = 0, opening = null; const lift = things.map(() => 0), want = things.map(() => 0), grains = things.map(() => 1), nudge = things.map(() => 0);
const extent = t => [Math.abs(Math.cos(t.r)) * t.w / 2 + Math.abs(Math.sin(t.r)) * t.h / 2, Math.abs(Math.sin(t.r)) * t.w / 2 + Math.abs(Math.cos(t.r)) * t.h / 2];
const keepIn = (t, x, y) => { const [a, b, c, d] = innerNow(), [ex, ey] = extent(t), mid = (lo, hi, v) => lo > hi ? (lo + hi) / 2 : Math.max(lo, Math.min(hi, v)); return [mid(a + ex, c - ex, x), mid(b + ey, d - ey, y)]; };
const under = i => { const t = things[i], at = box.order.indexOf(i); let z = 0; for (const j of box.order.slice(0, at)) { const o = things[j], [ax, ay] = extent(t), [bx, by] = extent(o); if (Math.abs(o.x - t.x) < (ax + bx) * .8 && Math.abs(o.y - t.y) < (ay + by) * .8) z = Math.max(z, o.rest + o.thick * o.w * .92); } return Math.min(z, 130); };
function tick(now) { // everything that moves by itself, and it stops by itself
  const dt = Math.min(50, now - (last || now)) / 1000; last = now; let busy = false; const k = still ? 1 : 1 - Math.exp(-dt * 13);
  things.forEach((t, i) => { if (t.rest == null) t.rest = 0; const goal = under(i); t.rest += (goal - t.rest) * k; const up = want[i] * (phone() ? 7 : 11); lift[i] += (up - lift[i]) * k; t.z = t.rest + lift[i]; t.s = opening?.i === i ? t.s : 1 + lift[i] * .0022; const fewer = Math.min(t.dust, grains[i]); t.dust += (fewer - t.dust) * (still ? 1 : 1 - Math.exp(-dt * 6));
    if (nudge[i]) { nudge[i] = Math.max(0, nudge[i] - dt * 2.2); t.r = t.home.r + Math.sin(nudge[i] * 14) * .028 * nudge[i]; busy = true; }
    if (Math.abs(goal - t.rest) > .15 || Math.abs(up - lift[i]) > .15 || t.dust - fewer > .01) busy = true; });
  if (!busy) last = 0; return busy;
}
function move(i, dx, dy) {
  const t = things[i]; const [x, y] = keepIn(t, t.x + dx, t.y + dy); dx = x - t.x; dy = y - t.y; const far = Math.hypot(dx, dy), n = Math.max(1, Math.min(12, Math.ceil(far / 5))); if (!far) return;
  for (let q = 0; q < n; q++) { t.x += dx / n; t.y += dy / n; if (t.rest < 2) box.push(i, dx / n, dy / n); } grains[i] = Math.max(.12, grains[i] - far / 260); lay(); box.wake(2);
}
const inside = (x, y, m = 5) => { const [a, b, c, d] = innerNow(); return x > a + m && x < c - m && y > b + m && y < d - m; };
const line = (a, b, w) => inside(...a, w * .5) && inside(...b, w * .5) && box.rake(...a, ...b, w, .9, phone() ? 1 : 1.5);
/* a rake is pulled: the hand goes ahead and the teeth trail behind it */
const TEETH = .455; const teeth = t => [t.x - Math.sin(t.r) * t.h * TEETH, t.y + Math.cos(t.r) * t.h * TEETH];
function pull(x, y) {
  const t = things[6], T0 = teeth(t), L = held.grip, [ia, ib, ic, id] = innerNow(), over = t.h * (TEETH + .5) - L + 4; x = Math.max(ia + over, Math.min(ic - over, x)); y = Math.max(ib + over, Math.min(id - over, y)); // the handle stays in the box too
  const d = Math.hypot(T0[0] - x, T0[1] - y) || 1; let T1 = [x + (T0[0] - x) / d * L, y + (T0[1] - y) / d * L]; const [a, b, c, e] = innerNow(), m = t.w * .55; T1 = [Math.max(a + m, Math.min(c - m, T1[0])), Math.max(b + m, Math.min(e - m, T1[1]))];
  const turn = Math.atan2(x - T1[0], T1[1] - y); if (Math.hypot(x - T1[0], y - T1[1]) > L * .4) t.r = t.home.r = turn; t.x = T1[0] + Math.sin(t.r) * t.h * TEETH; t.y = T1[1] - Math.cos(t.r) * t.h * TEETH;
  held.trail = held.trail || T0; if (Math.hypot(T1[0] - held.trail[0], T1[1] - held.trail[1]) > 3) { line(held.trail, T1, half()); held.trail = T1; } grains[6] = Math.max(.2, grains[6] - .01); box.wake(2);
}
function hands() {
  const handOnRake = (x, y) => { const t = things[6], dx = x - t.x, dy = y - t.y, lx = dx * Math.cos(t.r) + dy * Math.sin(t.r), ly = -dx * Math.sin(t.r) + dy * Math.cos(t.r), g = phone() ? 14 : 6; return Math.abs(ly) < t.h / 2 + g && Math.abs(lx) < (ly > t.h * .12 ? t.w / 2 : t.w * .17) + g ? ly : null; };
  let quiet = 0, walked = 0; const awake = () => { quiet = performance.now(); };
  addEventListener('pointerdown', e => { awake(); if (e.button) return; const i = links.indexOf(e.target.closest?.('.thing')); const x = e.clientX, y = e.clientY;
    if (i >= 0) { held = { i, x, y, far: 0 }; links[i].setPointerCapture(e.pointerId); }
    else if (e.target === canvas) { const ly = handOnRake(x, y); canvas.setPointerCapture(e.pointerId); if (ly != null) { held = { rake: 1, grip: Math.max(things[6].h * .30, things[6].h * TEETH - ly) }; box.top(6); want[6] = .35; lay(); box.wake(3); } else held = { sand: [x, y] }; } });
  addEventListener('pointermove', e => { awake(); const x = e.clientX, y = e.clientY;
    if (!held) { if (e.pointerType === 'mouse' && e.target === canvas) { const on = handOnRake(x, y) != null; canvas.style.cursor = on ? 'grab' : ''; if (want[6] !== +on) { want[6] = on ? 1 : 0; box.wake(2); } } return; }
    if (held.rake) return (e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]).forEach(q => pull(q.clientX, q.clientY));
    if (held.sand) { const [px, py] = held.sand, d = Math.hypot(x - px, y - py), slack = 7; if (d < slack + 2) return; const k = (d - slack) / d, q = [px + (x - px) * k, py + (y - py) * k]; line(held.sand, q, half()); held.sand = q; return; }
    const dx = x - held.x, dy = y - held.y; held.far += Math.hypot(dx, dy); held.x = x; held.y = y; if (held.far > 7) { if (!held.moved) { held.moved = 1; box.top(held.i); want[held.i] = 1; things[held.i].home.r = things[held.i].r; } move(held.i, dx, dy); } });
  const drop = () => { if (!held) return; if (held.moved) { links[held.i].dataset.moved = 1; setTimeout(i => delete links[i].dataset.moved, 60, held.i); if (!links[held.i].matches(':hover')) want[held.i] = 0; } if (held.rake) want[6] = 0; held = null; box.wake(3); }; addEventListener('pointerup', drop); addEventListener('pointercancel', drop);
  const open = (e, i, href) => { if (e.metaKey || e.ctrlKey || e.shiftKey || still) return; e.preventDefault(); const t = things[i], from = { x: t.x, y: t.y, r: t.r }, [a, b, c, d] = innerNow(), t0 = performance.now(); opening = { i }; box.top(i); want[i] = 5; grains[i] = 0; const up = () => { if (!opening) return; const k = Math.min(1, (performance.now() - t0) / 380), s = k * k * (3 - 2 * k); t.s = 1 + .42 * s; t.x = mix(from.x, (a + c) / 2, s * .35); t.y = mix(from.y, (b + d) / 2, s * .35); t.r = from.r * (1 - s); box.wake(2); k < 1 ? requestAnimationFrame(up) : (location.href = href); }; up(); };
  links.forEach((a, i) => { const nav = nameOf(things[i].k), on = () => { if (held && held.i !== i) return; want[i] = 1; grains[i] = Math.min(grains[i], .62); nav.classList.add('lit'); box.wake(2); }, off = () => { if (held?.i === i) return; want[i] = 0; nav.classList.remove('lit'); box.wake(2); };
    for (const el of [a, nav]) { el.addEventListener('pointerenter', e => { if (e.pointerType !== 'mouse') return; on(); if (el === nav && !still) { things[i].home.r = nudge[i] ? things[i].home.r : things[i].r; nudge[i] = 1; box.wake(2); } }); el.addEventListener('pointerleave', off); el.addEventListener('focus', () => el.matches(':focus-visible') && on()); el.addEventListener('blur', off); }
    a.addEventListener('click', e => { if (a.dataset.moved) { e.preventDefault(); return; } open(e, i, a.href); }); nav.addEventListener('click', e => open(e, i, nav.href));
    a.addEventListener('keydown', e => { const d = { ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16] }[e.key]; if (d) { e.preventDefault(); if (box.order.at(-1) !== i) box.top(i); move(i, ...d); } }); });
  addEventListener('pageshow', e => { if (!e.persisted) return; opening = null; held = null; want.fill(0); things.forEach((t, i) => { if (t.home) { [t.x, t.y] = keepIn(t, t.x, t.y); t.r = t.home.r; } t.s = 1; }); lay(); lampNow(); box.wake(3); });
  $('#calm').addEventListener('click', () => { grains.fill(1); start(); });
  /* leave the box alone for a while and the bird comes back */
  if (!still) setInterval(() => { if (document.hidden || held || walked || performance.now() - quiet < 40000) return; walked = 1; const [x0, y0, x1, y1] = innerNow(), u = phone() ? .55 : Math.max(.8, unit); let x = x1 - 20, y = y0 + (y1 - y0) * .53, a = Math.PI * .97, n = 0; const hop = setInterval(() => { if (document.hidden) return; const s = n % 2 ? 1 : -1; if (!things.some(t => { const [p, q] = extent(t); return Math.abs(t.x - x) < p && Math.abs(t.y - y) < q; })) box.foot(x + Math.cos(a + 1.57) * 8 * s * u, y + Math.sin(a + 1.57) * 8 * s * u, a + s * .14, u); x += Math.cos(a) * 36 * u; y += Math.sin(a) * 36 * u; a += Math.sin(n * .7) * .13; if (++n > 60 || x < x0 + 10) clearInterval(hop); }, 420); }, 5000);
}
window.__toy = { things, light, wake: n => box?.wake(n), get box() { return box; }, set hour(h) { hourNow = h; lampNow(); box && box.wake(2); } };
if (box) {
  start(); hands(); lampNow(); picture(`${DIR}sand${tag}.webp`).then(g => g && box?.ground(g)); picture(`${DIR}wood${tag}.webp`).then(w => w && box?.ground(null, w));
  const again = () => { lampNow(); box?.wake(2); }; if (fixed == null) setInterval(() => document.hidden || again(), 60000); document.addEventListener('visibilitychange', () => { if (document.hidden) return; if (T && T.day && new Date().toISOString().slice(0, 10) > T.day) location.reload(); else again(); }); // left open over midnight: new day, new sand
  let was = [innerWidth, innerHeight], w8; addEventListener('resize', () => { if (!box || innerWidth === was[0] && phone() && Math.abs(innerHeight - was[1]) < 130) return; was = [innerWidth, innerHeight]; clearTimeout(w8); w8 = setTimeout(() => { start(); lampNow(); }, 160); });
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); goFlat(); });
  await skins(); root.classList.add('done');
} else await flatly();
