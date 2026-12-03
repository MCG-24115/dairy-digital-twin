/* Live city viewer. Plays back one evaluation year of the actor engine from the payload.
   Exact: every daily and per-tick quantity (engine logs). Schematic: timing inside a tick, positions,
   corridor geometry. No network unless the user turns on street tiles. */
(async function () {
  'use strict';
  const $ = (s, el = document) => el.querySelector(s);
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, t) => a + (b - a) * t;
  const fmt = (x, d = 0) => (x == null || !isFinite(x)) ? '–' : x.toLocaleString('en-IN', {maximumFractionDigits: d, minimumFractionDigits: d});
  const pct = (x, d = 1) => (x == null || !isFinite(x)) ? '–' : (100 * x).toFixed(d) + '%';
  const hex = (h, a = 255) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16), a];
  const rnd = (a, b) => { const x = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return x - Math.floor(x); };
  const SVGNS = 'http://www.w3.org/2000/svg';   // XML namespace identifier, not fetched

  // ------------------------------------------------------------------ payload
  const P = JSON.parse($('#payload').textContent);
  async function bytesOf(d) {
    const bin = atob(d.b);
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    if (!d.z) return u.buffer;
    const s = new Blob([u]).stream().pipeThrough(new DecompressionStream('deflate'));
    return await new Response(s).arrayBuffer();
  }
  async function decode(d) {
    const buf = await bytesOf(d);
    if (d.t === 'f32') return new Float32Array(buf);
    const src = d.t === 'u8' ? new Uint8Array(buf) : new Uint16Array(buf);
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = src[i] * d.s;
    return out;
  }
  async function decodeTree(o) {
    if (o && typeof o === 'object' && 'b' in o && 't' in o && 'n' in o) return decode(o);
    if (Array.isArray(o)) return o;
    if (o && typeof o === 'object') {
      const out = {};
      for (const k of Object.keys(o)) out[k] = await decodeTree(o[k]);
      return out;
    }
    return o;
  }
  if (typeof DecompressionStream === 'undefined') {
    document.body.innerHTML = '<p style="padding:20px">This browser cannot inflate the payload (no DecompressionStream). Use a current Chrome, Edge, Firefox or Safari.</p>';
    return;
  }
  const META = P.meta, G = P.city;
  const RUNS = [];
  for (const r of P.runs) {
    const R = {label: r.label, decisions: r.decisions, goals: r.goals};
    for (const k of ['calendar', 'city', 'hubs', 'wards', 'routes', 'shops', 'darks']) R[k] = await decodeTree(r[k]);
    RUNS.push(R);
  }
  const ND = META.days, NS = G.shops.lonlat.length, NDS = G.darks.lonlat.length, NH = 5, NW = 15;
  const NR = G.routes.length, PR = META.params, DATE0 = new Date(META.date0 + 'T00:00:00');
  const COMPARE = RUNS.length === 2;

  // ------------------------------------------------------------------ look
  const C = {teal: '#1fb5a5', amber: '#e69f00', verm: '#e2552d', sky: '#56b4e9', violet: '#9b7fe6', gold: '#f0c94a',
             pink: '#f28cc0', cyan: '#5fd3e6', white: '#f4f7fb', muted: '#7d8a99'};
  // hub identity: muted colours (+ the number on the depot); saturated colours are reserved for status
  const HUBC = ['#8fb3d9', '#d9c27a', '#84c9a5', '#b9c46a', '#c7c7d1'];
  const THEMES = {
    'Baseline': {bg: '#0b1220', fill: '#1b2a40', line: '#5f7a99', badge: 'BASELINE', bc: '#8fb3d9'},
    'S1 Flood': {bg: '#0a1620', fill: '#12304a', line: '#3c8dbc', badge: 'S1 FLOOD', bc: C.sky},
    'S2 Hotter summer': {bg: '#160f0b', fill: '#33200f', line: '#c98a3a', badge: 'S2 HEAT', bc: C.amber},
    'S3 Reefer crunch': {bg: '#071417', fill: '#0c2a30', line: '#49c6d1', badge: 'S3 REEFERS', bc: '#9fe8f0'},
    'S4 Perfect storm': {bg: '#170b0f', fill: '#33141c', line: '#c2455a', badge: 'S4 STORM', bc: '#ff7a8a'},
    'S5 Hub failure': {bg: '#101114', fill: '#24262b', line: '#8a8f98', badge: 'S5 HUB FAIL', bc: C.verm},
  };
  const TH = THEMES[META.scenario] || THEMES.Baseline;
  document.documentElement.style.setProperty('--theme-bg', TH.bg);
  document.documentElement.style.setProperty('--theme-accent', TH.bc);
  $('#app').dataset.theme = META.scenario.split(' ')[0];
  const fillColor = (f, a = 235) => {               // teal -> amber -> vermilion (colour-blind safe ramp)
    if (!isFinite(f)) return [120, 130, 140, a];
    const s = clamp((f - 0.80) / 0.17, 0, 1);
    const A = s > 0.5 ? hex(C.amber) : hex(C.verm), B = s > 0.5 ? hex(C.teal) : hex(C.amber);
    const u = s > 0.5 ? (s - 0.5) * 2 : s * 2;
    return [lerp(A[0], B[0], u), lerp(A[1], B[1], u), lerp(A[2], B[2], u), a];
  };

  // phase windows (fraction of the day); at >= 4x the choreography collapses to 4 beats
  const WN = {plan: [0, .05], milk: [.05, .12], ship: [.12, .22], vans: [.22, .34], am: [.34, .42], late: [.40, .48],
              cut: [.48, .55], second: [.55, .63], pm: [.63, .73], mt: [.73, .79], mum: [.79, .85], close: [.85, .91],
              orders: [.91, .96], hh: [.96, 1]};
  const WF = {plan: [0, .04], milk: [0, .12], ship: [.02, .16], vans: [.08, .34], am: [.18, .36], late: [.08, .34],
              cut: [.36, .5], second: [.4, .55], pm: [.5, .78], mt: [.5, .78], mum: [.16, .78], close: [.78, .94],
              orders: [.8, .94], hh: [.92, 1]};
  const inW = (w, ph) => ph >= w[0] && ph < w[1];
  const env = (w, ph) => inW(w, ph) ? Math.sin(Math.PI * (ph - w[0]) / (w[1] - w[0])) : 0;

  // ------------------------------------------------------------------ state
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const S = {t: 0, playing: false, speed: 1, ready: false, started: false, sel: null, dirty: true, lastDay: -1,
             reduced, wardMetric: 'fill', tiles: false, stats: false, view: null,
             show: {wards: true, routes: false, vans: true, flows: true, shops: true, darks: true, supers: true,
                    labels: true, info: false, spill: true, waste: true, hatch: true, inset: true}};
  const W = () => (S.speed >= 4 ? WF : WN);
  const day = () => Math.min(ND - 1, Math.floor(S.t));
  const phase = () => S.t - Math.floor(S.t);

  // ------------------------------------------------------------------ static geometry
  const shopPos = G.shops.lonlat, dsPos = G.darks.lonlat, depPos = G.depots, plant = G.plant;
  const shopR = G.shops.mean_units.map(u => 2 + 3.2 * Math.sqrt(u / Math.max(...G.shops.mean_units)));
  const SHOPS = shopPos.map((p, i) => ({i, p}));
  const DARKS = dsPos.map((p, i) => ({i, p}));
  const DEPOTS = depPos.map((p, h) => ({h, p}));
  const SUPERS = G.supermarkets.lonlat.map((p, i) => ({i, p, office: G.supermarkets.office[i]}));
  const WARDPOLY = [];
  G.wards.forEach(w => w.rings.forEach(r => WARDPOLY.push({w: w.idx, hub: w.hub_idx, poly: r})));
  const routeOf = (h, r) => h * PR.routes_per_hub + r;
  // nearest dark store of the same hub (spill target)
  const spillTo = shopPos.map((p, i) => {
    let best = -1, bd = 1e9;
    DARKS.forEach(d => { if (G.darks.hub[d.i] !== G.shops.hub[i]) return;
      const dd = (d.p[0] - p[0]) ** 2 + (d.p[1] - p[1]) ** 2; if (dd < bd) { bd = dd; best = d.i; } });
    return best;
  });
  // hatch stripes clipped to each hub's wards (S5 failure)
  function hatch(h) {
    const rings = G.wards.filter(w => w.hub_idx === h).flatMap(w => w.rings);
    const all = rings.flat(); const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const out = [], step = 0.0045;
    for (let c = (y0 - x1); c < (y1 - x0); c += step) {         // lines y = x + c
      const pts = [];
      for (const r of rings) for (let k = 0; k < r.length - 1; k++) {
        const [ax, ay] = r[k], [bx, by] = r[k + 1];
        const fa = ay - ax - c, fb = by - bx - c;
        if ((fa > 0) !== (fb > 0)) { const u = fa / (fa - fb); pts.push(ax + u * (bx - ax)); }
      }
      pts.sort((a, b) => a - b);
      for (let k = 0; k + 1 < pts.length; k += 2) out.push({path: [[pts[k], pts[k] + c], [pts[k + 1], pts[k + 1] + c]]});
    }
    return out;
  }
  const HATCH = [0, 1, 2, 3, 4].map(hatch);
  const MILKSRC = [[plant[0] - 0.22, plant[1] + 0.13], [plant[0] + 0.08, plant[1] + 0.2], [plant[0] - 0.3, plant[1] - 0.06]];
  const bounds = (() => { const a = G.wards.flatMap(w => w.rings.flat()).concat([plant, G.warehouse]);
    return [[Math.min(...a.map(p => p[0])), Math.min(...a.map(p => p[1]))], [Math.max(...a.map(p => p[0])), Math.max(...a.map(p => p[1]))]]; })();

  // ------------------------------------------------------------------ icon atlas (drawn once at load)
  const ICONS = {};
  const atlas = (() => {
    const cv = document.createElement('canvas'); cv.width = 64 * 8; cv.height = 64;
    const g = cv.getContext('2d'); g.fillStyle = '#fff'; g.strokeStyle = '#fff'; g.lineWidth = 5; g.lineJoin = 'round';
    const draw = (name, k, fn) => { g.save(); g.translate(64 * k, 0); fn(); g.restore(); ICONS[name] = {x: 64 * k, y: 0, width: 64, height: 64, mask: true}; };
    draw('hex', 0, () => { g.beginPath(); for (let i = 0; i < 6; i++) { const a = Math.PI / 3 * i + Math.PI / 6; g.lineTo(32 + 28 * Math.cos(a), 32 + 28 * Math.sin(a)); } g.closePath(); g.fill();
      g.globalCompositeOperation = 'destination-out'; g.fillRect(22, 14, 8, 16); g.fillRect(34, 20, 8, 10); g.fillRect(18, 32, 28, 14); });
    draw('diamond', 1, () => { g.beginPath(); g.moveTo(32, 3); g.lineTo(61, 32); g.lineTo(32, 61); g.lineTo(3, 32); g.closePath(); g.fill(); });
    draw('bag', 2, () => { g.beginPath(); g.roundRect(6, 6, 52, 52, 10); g.fill(); g.globalCompositeOperation = 'destination-out';
      g.beginPath(); g.roundRect(18, 26, 28, 22, 3); g.fill(); g.lineWidth = 4; g.beginPath(); g.arc(32, 26, 8, Math.PI, 0); g.stroke(); });
    draw('cart', 3, () => { g.fillRect(4, 4, 56, 56); g.globalCompositeOperation = 'destination-out'; g.lineWidth = 5;
      g.beginPath(); g.moveTo(12, 16); g.lineTo(20, 16); g.lineTo(26, 40); g.lineTo(48, 40); g.lineTo(52, 22); g.lineTo(22, 22); g.stroke();
      g.beginPath(); g.arc(28, 48, 4, 0, 7); g.arc(46, 48, 4, 0, 7); g.fill(); });
    draw('pallet', 4, () => { g.beginPath(); g.roundRect(5, 5, 54, 54, 12); g.fill(); g.globalCompositeOperation = 'destination-out';
      g.fillRect(14, 20, 36, 6); g.fillRect(14, 32, 36, 6); g.fillRect(14, 44, 8, 6); g.fillRect(28, 44, 8, 6); g.fillRect(42, 44, 8, 6); });
    draw('bolt', 5, () => { g.beginPath(); g.moveTo(36, 2); g.lineTo(12, 36); g.lineTo(30, 36); g.lineTo(24, 62); g.lineTo(52, 24); g.lineTo(34, 24); g.closePath(); g.fill(); });
    draw('truck', 6, () => { g.beginPath(); g.roundRect(2, 18, 44, 28, 6); g.fill(); g.beginPath(); g.roundRect(44, 26, 18, 20, 4); g.fill();
      g.beginPath(); g.arc(14, 50, 6, 0, 7); g.arc(50, 50, 6, 0, 7); g.fill(); });
    draw('tick', 7, () => { g.beginPath(); g.moveTo(8, 8); g.lineTo(56, 8); g.lineTo(56, 56); g.closePath(); g.fill(); });
    return cv.toDataURL();
  })();

  // ------------------------------------------------------------------ per-day derived data (cached)
  const cache = new Map();
  function dayData(R, ri, d) {
    const fast = S.speed >= 4, key = `${ri}|${d}|${fast}`;
    if (cache.has(key)) return cache.get(key);
    const w = fast ? WF : WN, T = x => x * 1000;
    const sh = R.shops, rt = R.routes, hb = R.hubs, cal = R.calendar, cy = R.city;
    const failed = h => cal.hub_failed[d * NH + h] > 0;
    const vans = [], late = [], flows = [], spill = [];
    const maxLoad = R._maxLoad || (R._maxLoad = Math.max(1, ...rt.load));
    for (let k = 0; k < NR; k++) {
      const ro = G.routes[k];
      if (!ro.shops.length) continue;
      const L = rt.load[d * NR + k], La = rt.load_after[d * NR + k], isLate = rt.late[d * NR + k] > 0;
      const width = 1.5 + 4 * Math.sqrt(L / maxLoad);
      const ts = win => ro.cum.map(c => T(win[0] + c * (win[1] - win[0]) * 0.9));
      if (L - La > 1e-6) (isLate ? late : vans).push({path: ro.path, ts: ts(isLate ? w.late : w.vans), color: hex(isLate ? C.amber : C.teal), width, k});
      if (La > 1e-6) vans.push({path: ro.path, ts: ts(w.second), color: hex(C.violet), width, k});
    }
    // plant -> hub particles (count proportional to the dawn shipment, capped at 120 per arc)
    const U = R._U || (R._U = Math.max(1, ...hb.shipped_dawn) / 120);
    const travel = (w.ship[1] - w.ship[0]) * 0.45;
    const particle = (from, to, n, win, color, seed, wd = 2.5) => {
      const tr = (win[1] - win[0]) * 0.45;
      for (let j = 0; j < n; j++) {
        const t0 = win[0] + (win[1] - win[0] - tr) * ((j + rnd(seed, j)) / Math.max(1, n));
        flows.push({path: [from, to], ts: [T(t0), T(t0 + tr)], color, width: wd});
      }
    };
    for (let h = 0; h < NH; h++) {
      if (failed(h)) continue;
      particle(plant, depPos[h], Math.min(120, Math.round(hb.shipped_dawn[d * NH + h] / U)), w.ship, hex(HUBC[h]), d * 7 + h);
      if (cal.second_hubs[d * NH + h] > 0 && hb.shipped_after[d * NH + h] > 0)
        particle(plant, depPos[h], Math.min(120, Math.max(6, Math.round(hb.shipped_after[d * NH + h] / U))),
                 [w.second[0], w.second[0] + 0.5 * (w.second[1] - w.second[0])], hex(C.violet), d * 11 + h, 3);
    }
    const dsU = R._dsU || (R._dsU = Math.max(1, ...R.darks.deliv_dawn) / 12);
    for (let i = 0; i < NDS; i++) {
      const n = Math.round((R.darks.deliv_dawn[d * NDS + i]) / dsU);
      if (n > 0) particle(plant, dsPos[i], Math.min(12, n), w.ship, hex(C.cyan, 200), d * 13 + i, 1.5);
    }
    const mtU = R._mtU || (R._mtU = Math.max(1, ...cy.mt_take) / 30);
    particle(plant, G.warehouse, Math.min(30, Math.round(cy.mt_take[d] / mtU)), w.ship, hex('#c9d4e0', 220), d * 17, 2);
    const milkMax = R._milk || (R._milk = Math.max(...cy.milk)), milkMin = R._milkmin || (R._milkmin = Math.min(...cy.milk));
    const nm = Math.round(30 + 120 * Math.pow((cy.milk[d] - milkMin) / Math.max(1, milkMax - milkMin), 1.5));
    MILKSRC.forEach((src, j) => particle(src, plant, Math.round(nm / 3), w.milk, hex('#e8f1ff', 210), d * 19 + j, 2));
    // spill: stocked-out shops send app orders to a dark store of the same hub
    for (let i = 0; i < NS; i++) {
      const s = sh.spill[d * NS + i];
      if (s > 0 && spillTo[i] >= 0) particle(shopPos[i], dsPos[spillTo[i]], Math.min(3, Math.ceil(s / 4)), w.pm, hex(C.pink, 220), d * 23 + i, 1.2);
    }
    // van arrival time per shop (flash), the shop's own route and window
    const arr = new Float32Array(NS).fill(-1e6), arr2 = new Float32Array(NS).fill(-1e6);   // -1e6 = no arrival today
    for (let i = 0; i < NS; i++) {
      const k = routeOf(G.shops.hub[i], G.shops.route[i]), f = G.shops.frac[i];
      const win = rt.late[d * NR + k] > 0 ? w.late : w.vans;
      if (sh.deliv_m[d * NS + i] > 0 || sh.refused[d * NS + i] > 0) arr[i] = T(win[0] + f * (win[1] - win[0]) * 0.9);
      if (sh.deliv_after[d * NS + i] > 0) arr2[i] = T(w.second[0] + f * (w.second[1] - w.second[0]) * 0.9);
    }
    // Mumbai trucks (inset): leave at tick 3, reach Mumbai at tick 13; reefers white-blue, ordinary orange
    const route = cy.route[d], trucks = [];
    if (route > 0) {
      const path = route < 1 ? G.mumbai.old_highway : G.mumbai.expressway;
      const nC = Math.min(30, Math.round(cy.mum_go_cold[d] / PR.reefer_load)), nO = Math.min(20, Math.ceil(cy.mum_go_ordinary[d] / PR.reefer_load - 1e-9));
      const add = (n, color, seed) => { for (let j = 0; j < n; j++) {
        const t0 = w.ship[0] + 0.12 * rnd(seed, j), t1 = w.mum[1] - 0.05 * rnd(seed + 1, j);
        trucks.push({path, ts: path.map((_, q) => T(t0 + (t1 - t0) * q / (path.length - 1))), color}); } };
      add(nC, hex('#cfe8ff'), d * 29); add(nO, hex(C.amber), d * 31);
    }
    const out = {vans, late, flows, arr, arr2, trucks};
    cache.set(key, out);
    if (cache.size > 12) cache.delete(cache.keys().next().value);
    return out;
  }

  // layer data arrays are kept by reference (per day): deck.gl regenerates attributes when the array changes
  const MEMO = new Map();
  const memo = (key, f) => { let v = MEMO.get(key); if (v === undefined) { v = f(); MEMO.set(key, v);
    if (MEMO.size > 800) MEMO.delete(MEMO.keys().next().value); } return v; };
  const ONE = [0], PLANT_D = [{p: G.plant}], WH_D = [{p: G.warehouse}], OLD_D = [G.mumbai.old_highway], EXP_D = [G.mumbai.expressway];
  const ROUTES_NZ = G.routes.filter(r => r.shops.length);

  // ------------------------------------------------------------------ helpers on the data
  const shopFill = (R, d, i) => { const dem = R.shops.dem_m[d * NS + i] + R.shops.dem_a[d * NS + i];
    return dem > 0 ? (R.shops.sold_m[d * NS + i] + R.shops.sold_a[d * NS + i]) / dem : 1; };
  const dsFill = (R, d, i) => { const dem = R.darks.dem[d * NDS + i]; return dem > 0 ? R.darks.sold[d * NDS + i] / dem : 1; };
  const stockOpen = (R, d, i) => d > 0 ? R.shops.stock_close[(d - 1) * NS + i] : R.shops.stock_open0[i];
  const wardCut = (R, d, w) => R.wards.cut_hours[d * NW + w];
  const shopDead = (R, d, i) => { const h = wardCut(R, d, G.shops.ward[i]); return G.shops.battery[i] ? h > PR.battery_hours : h > 0; };
  const avg7 = (arr, d) => { let s = 0, n = 0; for (let k = Math.max(0, d - 6); k <= d; k++) { s += arr[k]; n++; } return s / n; };
  const dateOf = d => new Date(DATE0.getTime() + d * 86400000);
  const DOW = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'], MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const dayLabel = d => { const x = dateOf(d); return `${DOW[x.getDay()]} ${x.getDate()} ${MON[x.getMonth()]} (wk ${Math.floor(d / 7)})`; };
  const wardMetric = (R, d, w) => {
    if (S.wardMetric === 'fill') return R.wards.kir_fill[d * NW + w];
    if (S.wardMetric === 'waste') { let s = 0; for (let k = 0; k < NW; k++) s += R.wards.kir_waste[d * NW + k]; return s > 0 ? R.wards.kir_waste[d * NW + w] / s : 0; }
    if (S.wardMetric === 'cut') return R.wards.cut_hours[d * NW + w];
    const h = Math.floor(w / 3); const lost = R.hubs.migrant[d * NH + h] + R.hubs.rival[d * NH + h];
    return lost / Math.max(1, lost + R.hubs.loyal[d * NH + h]);
  };
  const wardColor = v => {
    if (S.wardMetric === 'fill') return fillColor(v, 38);     // light, so the scenario's ward tint shows through
    const s = S.wardMetric === 'cut' ? clamp(v / 8, 0, 1) : clamp(v / (S.wardMetric === 'waste' ? 0.25 : 0.15), 0, 1);
    const base = S.wardMetric === 'cut' ? hex(C.violet) : hex(C.verm);
    return [base[0], base[1], base[2], 20 + 110 * s];
  };

  // ------------------------------------------------------------------ maps (deck over MapLibre)
  const glOk = (() => { try { return !!document.createElement('canvas').getContext('webgl2'); } catch (e) { return false; } })();
  const offlineStyle = () => ({
    version: 8, name: 'live-offline',
    sources: {wards: {type: 'geojson', data: {type: 'FeatureCollection', features: G.wards.map(w => ({type: 'Feature', properties: {hub: w.hub_idx},
                     geometry: {type: 'MultiPolygon', coordinates: w.rings.map(r => [r])}}))}},
              hubs: {type: 'geojson', data: {type: 'FeatureCollection', features: G.hub_outlines.map((paths, h) => ({type: 'Feature',
                     properties: {color: HUBC[h]}, geometry: {type: 'MultiLineString', coordinates: paths}}))}}},
    layers: [{id: 'bg', type: 'background', paint: {'background-color': TH.bg}},
             {id: 'ward-fill', type: 'fill', source: 'wards', paint: {'fill-color': TH.fill, 'fill-opacity': 0.85}},
             {id: 'ward-line', type: 'line', source: 'wards', paint: {'line-color': TH.line, 'line-width': 1.2, 'line-opacity': 0.9}},
             {id: 'hub-line', type: 'line', source: 'hubs', paint: {'line-color': ['get', 'color'], 'line-width': 2, 'line-opacity': 0.85}}]});
  const TILE_STYLE = 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';   // optional, online only

  const grid = $('#mapgrid');
  if (COMPARE) { grid.classList.add('two'); $('#tl').classList.add('cmp'); }
  const VIEWS = RUNS.map((R, ri) => {
    const wrap = document.createElement('div'); wrap.className = 'mapwrap';
    wrap.innerHTML = `<div class="ml"></div><canvas></canvas><div class="maplabel">${COMPARE ? (ri ? 'B · ' : 'A · ') : ''}${R.label}</div>`;
    grid.appendChild(wrap);
    return {R, ri, wrap, ml: $('.ml', wrap), canvas: $('canvas', wrap), map: null, deck: null};
  });

  function fitView(el) {
    const w = Math.max(200, el.clientWidth), h = Math.max(200, el.clientHeight);
    const vp = new deck.WebMercatorViewport({width: w, height: h}).fitBounds(bounds, {padding: {top: 46, bottom: 24, left: 24, right: 24}});
    return {longitude: vp.longitude, latitude: vp.latitude, zoom: vp.zoom, pitch: 0, bearing: 0};
  }
  function setView(vs) {
    S.view = vs;
    for (const v of VIEWS) {
      if (v.deck) v.deck.setProps({viewState: vs});
      if (v.map) v.map.jumpTo({center: [vs.longitude, vs.latitude], zoom: vs.zoom, bearing: vs.bearing || 0, pitch: vs.pitch || 0});
    }
    S.dirty = true;
  }
  function flyTo(target) {
    const vs = Object.assign({}, S.view, target, {transitionDuration: S.reduced ? 0 : 900,
                                                   transitionInterpolator: new deck.FlyToInterpolator()});
    for (const v of VIEWS) if (v.deck) v.deck.setProps({viewState: vs});
    S.view = vs;
  }

  function initMaps() {
    if (!glOk) { $('#nogl').hidden = false; return; }
    S.view = fitView(VIEWS[0].wrap);
    for (const v of VIEWS) {
      try {
        v.map = new maplibregl.Map({container: v.ml, style: offlineStyle(), interactive: false, attributionControl: false,
                                    center: [S.view.longitude, S.view.latitude], zoom: S.view.zoom, fadeDuration: 0});
      } catch (e) { v.map = null; }
      v.deck = new deck.Deck({
        canvas: v.canvas, views: new deck.MapView({repeat: false}), viewState: S.view,
        controller: {dragRotate: true, doubleClickZoom: true, touchRotate: true},
        onViewStateChange: ({viewState}) => { setView(viewState); return viewState; },
        getTooltip: info => tooltip(v, info), onClick: info => pick(v, info),
        onAfterRender: () => { if (S.ready && !window.__liveReady) window.__liveReady = true; },
        layers: [], useDevicePixels: Math.min(2, window.devicePixelRatio || 1),
      });
    }
  }

  // ------------------------------------------------------------------ layers (rebuilt as cheap descriptors each frame)
  const TL = deck.TripsLayer, SL = deck.ScatterplotLayer, PL = deck.PathLayer, IL = deck.IconLayer, TX = deck.TextLayer,
        AL = deck.ArcLayer, PG = deck.PolygonLayer;
  const DF = new deck.DataFilterExtension({filterSize: 1});
  const DASH = new deck.PathStyleExtension({dash: true});
  function layers(v) {
    const R = v.R, ri = v.ri, d = day(), ph = phase(), w = W(), dd = dayData(R, ri, d), ct = ph * 1000;
    const cal = R.calendar, hb = R.hubs, sh = R.shops, cy = R.city, show = S.show, motion = !S.reduced;
    const id = s => `${s}-${ri}`, out = [];
    const cutOn = inW([w.cut[0], w.close[0]], ph);
    // wards: chosen metric (low alpha), then power cuts (darkness ~ hours, brief flicker)
    if (show.wards) out.push(new PG({id: id('wards'), data: WARDPOLY, getPolygon: o => o.poly, pickable: true, stroked: false,
      getFillColor: o => wardColor(wardMetric(R, d, o.w)), updateTriggers: {getFillColor: [d, S.wardMetric]}}));
    if (cutOn) {
      const flick = motion && inW(w.cut, ph) ? 0.75 + 0.25 * Math.sin(ph * 900) : 1;
      out.push(new PG({id: id('cut'), data: memo(`cut${ri}|${d}`, () => WARDPOLY.filter(o => wardCut(R, d, o.w) > 0)), getPolygon: o => o.poly,
        getFillColor: o => [0, 0, 0, 40 + 150 * clamp(wardCut(R, d, o.w) / 8, 0, 1)], stroked: false, opacity: flick,
        updateTriggers: {getFillColor: d}}));
    }
    // S5: failed hub hatched red, no vans
    if (show.hatch) for (let h = 0; h < NH; h++) if (cal.hub_failed[d * NH + h] > 0)
      out.push(new PL({id: id('hatch' + h), data: HATCH[h], getPath: o => o.path, getColor: hex(C.verm, 140), widthMinPixels: 1.2}));
    if (show.routes) out.push(new PL({id: id('routes'), data: ROUTES_NZ, getPath: r => r.path,
      getColor: r => hex(HUBC[r.hub], 50), widthMinPixels: 1}));
    if (S.sel && S.sel.kind === 'shop') {
      const ro = G.routes[routeOf(G.shops.hub[S.sel.id], G.shops.route[S.sel.id])];
      out.push(new PL({id: id('selroute'), data: memo(`sel${S.sel.id}`, () => [ro]), getPath: r => r.path, getColor: [255, 255, 255, 170], widthMinPixels: 3}));
    }
    // flows: plant -> hub arcs (width ~ today's dawn shipment) and the particles on them
    if (show.flows) {
      const mx = R._U * 120;
      out.push(new AL({id: id('arcs'), data: DEPOTS, getSourcePosition: plant, getTargetPosition: o => o.p,
        getSourceColor: o => hex(HUBC[o.h], 110), getTargetColor: o => hex(HUBC[o.h], 110),
        getWidth: o => cal.hub_failed[d * NH + o.h] > 0 ? 0 : 1 + 6 * Math.sqrt(hb.shipped_dawn[d * NH + o.h] / mx),
        widthUnits: 'pixels', updateTriggers: {getWidth: d}}));
      out.push(new AL({id: id('fans'), data: DARKS, getSourcePosition: plant, getTargetPosition: o => o.p,
        getSourceColor: hex(C.cyan, 35), getTargetColor: hex(C.cyan, 35), getWidth: 1, widthUnits: 'pixels'}));
      if (motion) out.push(new TL({id: id('flows'), data: dd.flows, getPath: o => o.path, getTimestamps: o => o.ts,
        getColor: o => o.color, getWidth: o => o.width, widthUnits: 'pixels', capRounded: true, trailLength: 22,
        currentTime: ct, fadeTrail: true, updateTriggers: {getPath: [d, S.speed >= 4]}}));
    }
    // vans: on-time teal, late amber dashed, second drop violet; width ~ route load
    if (show.vans) {
      out.push(new TL({id: id('vans'), data: dd.vans, getPath: o => o.path, getTimestamps: o => o.ts, getColor: o => o.color,
        getWidth: o => o.width, widthUnits: 'pixels', capRounded: true, jointRounded: true, trailLength: motion ? 45 : 1000,
        currentTime: ct, fadeTrail: motion}));
      // late: amber trail over a dashed amber route line (dash + trips exceeds 16 vertex attributes on many GPUs)
      if (inW([w.late[0] - 0.02, w.late[1] + 0.04], ph) || !motion) out.push(new PL({id: id('lateroute'), data: dd.late,
        getPath: o => o.path, getColor: hex(C.amber, 150), getWidth: 1.6, widthUnits: 'pixels', extensions: [DASH],
        getDashArray: [4, 3], dashJustified: false, updateTriggers: {getPath: d}}));
      out.push(new TL({id: id('late'), data: dd.late, getPath: o => o.path, getTimestamps: o => o.ts, getColor: o => o.color,
        getWidth: o => o.width, widthUnits: 'pixels', trailLength: motion ? 60 : 1000, currentTime: ct, fadeTrail: motion}));
    }
    // info lines: evening orders shop -> hub -> plant (dotted)
    if (show.info && inW(w.orders, ph)) out.push(new PL({id: id('info'), data: memo(`info${ri}|${d}`, () => SHOPS.filter(o => sh.order[d * NS + o.i] > 0)),
      getPath: o => [o.p, depPos[G.shops.hub[o.i]], plant], getColor: [200, 210, 225, 60], widthMinPixels: 0.6,
      extensions: [DASH], getDashArray: [1, 3], updateTriggers: {getPath: d}}));
    // shops: fill colour = today's fill; outline = caution; hollow when the fridge is dead in a cut
    if (show.shops) {
      const am = inW(w.am, ph), pm = inW(w.pm, ph);
      if ((am || pm) && motion) {
        const e = env(am ? w.am : w.pm, ph), key = am ? 'sold_m' : 'sold_a', dk = am ? 'dem_m' : 'dem_a';
        out.push(new SL({id: id('pulse'), data: SHOPS, getPosition: o => o.p, radiusUnits: 'pixels',
          getRadius: o => shopR[o.i] + 6 * Math.sqrt(sh[key][d * NS + o.i] / 60), getFillColor: [255, 255, 255, 28], opacity: e,
          updateTriggers: {getRadius: [d, key]}}));
        out.push(new SL({id: id('stockout'), data: memo(`so${ri}|${d}|${key}`, () => SHOPS.filter(o => sh[dk][d * NS + o.i] > sh[key][d * NS + o.i] + 1e-6)),
          getPosition: o => o.p, radiusUnits: 'pixels', getRadius: o => shopR[o.i] + 3, stroked: true, filled: false,
          getLineColor: hex(C.verm), lineWidthUnits: 'pixels', getLineWidth: 1.6, opacity: 0.4 + 0.6 * (Math.sin(ph * 400) > 0),
          updateTriggers: {getPosition: [d, key]}}));
      }
      if (cutOn) out.push(new SL({id: id('sour'), data: memo(`sour${ri}|${d}`, () => SHOPS.filter(o => sh.sour[d * NS + o.i] > 0)), getPosition: o => o.p,
        radiusUnits: 'pixels', getRadius: o => shopR[o.i] + 3 + Math.min(8, 1.2 * Math.sqrt(sh.sour[d * NS + o.i])), getFillColor: [150, 175, 130, 80],
        updateTriggers: {getPosition: d}}));
      out.push(new SL({id: id('shops'), data: SHOPS, getPosition: o => o.p, pickable: true, radiusUnits: 'pixels',
        getRadius: o => shopR[o.i], stroked: true, lineWidthUnits: 'pixels',
        getFillColor: o => (cutOn && shopDead(R, d, o.i)) ? [0, 0, 0, 0] : fillColor(shopFill(R, d, o.i)),
        getLineColor: o => (cutOn && shopDead(R, d, o.i)) ? fillColor(shopFill(R, d, o.i)) : [235, 240, 248, 200],
        getLineWidth: o => 0.4 + 2.2 * clamp(sh.caution[d * NS + o.i] - 1, 0, 1),
        updateTriggers: {getFillColor: [d, cutOn], getLineColor: [d, cutOn], getLineWidth: d}}));
      if (cutOn) out.push(new IL({id: id('bolt'), data: memo(`bolt${ri}|${d}`, () => SHOPS.filter(o => G.shops.battery[o.i] && wardCut(R, d, G.shops.ward[o.i]) > 0)),
        getPosition: o => o.p, iconAtlas: atlas, iconMapping: ICONS, getIcon: () => 'bolt', getSize: 10, sizeUnits: 'pixels',
        getColor: hex(C.gold), getPixelOffset: [6, -6], updateTriggers: {getPosition: d}}));
      // van passes the shop: white flash (red if it refused units); second drop flash violet
      if (motion) {
        out.push(new SL({id: id('flash'), data: SHOPS, getPosition: o => o.p, radiusUnits: 'pixels', getRadius: o => shopR[o.i] + 4,
          getFillColor: o => sh.refused[d * NS + o.i] > 0 ? hex(C.verm, 230) : [255, 255, 255, 220],
          extensions: [DF], getFilterValue: o => dd.arr[o.i], filterRange: [ct - 14, ct],
          updateTriggers: {getFilterValue: [d, S.speed >= 4], getFillColor: d}}));
        out.push(new SL({id: id('flash2'), data: SHOPS, getPosition: o => o.p, radiusUnits: 'pixels', getRadius: o => shopR[o.i] + 4,
          getFillColor: hex(C.violet, 230), extensions: [DF], getFilterValue: o => dd.arr2[o.i], filterRange: [ct - 14, ct],
          updateTriggers: {getFilterValue: [d, S.speed >= 4]}}));
      }
      if (S.show.waste && inW(w.close, ph)) {
        const g = (ph - w.close[0]) / (w.close[1] - w.close[0]);
        out.push(new SL({id: id('waste'), data: memo(`waste${ri}|${d}`, () => SHOPS.filter(o => sh.waste[d * NS + o.i] > 0.05)), getPosition: o => o.p,
          radiusUnits: 'pixels', getRadius: o => (2 + Math.min(10, 1.5 * Math.sqrt(sh.waste[d * NS + o.i]))) * (0.4 + g),
          getFillColor: [190, 170, 150, 120], opacity: 1 - g, updateTriggers: {getPosition: d}}));
      }
      if (cal.festival[d] > 0 && motion) out.push(new SL({id: id('fest'), data: memo(`fest${d}`, () => SHOPS.filter(o => rnd(o.i, d) < 0.12)),
        getPosition: o => o.p, radiusUnits: 'pixels', getRadius: 1.6, getFillColor: hex(C.gold), opacity: 0.5 + 0.5 * Math.sin(ph * 60),
        getPixelOffset: [0, 0], updateTriggers: {getPosition: d}}));
    }
    // dark stores, supermarkets, warehouse
    if (show.darks) {
      const drop = inW(w.mt, ph) ? 1 : 0;
      out.push(new IL({id: id('darks'), data: DARKS, pickable: true, getPosition: o => o.p, iconAtlas: atlas, iconMapping: ICONS,
        getIcon: () => 'bag', getSize: 15 + 3 * drop, sizeUnits: 'pixels', getColor: o => fillColor(dsFill(R, d, o.i)),
        updateTriggers: {getColor: d, getSize: drop}}));
      out.push(new IL({id: id('dslost'), data: memo(`dsl${ri}|${d}`, () => DARKS.filter(o => R.darks.lost[d * NDS + o.i] > 0.5)), getPosition: o => o.p,
        iconAtlas: atlas, iconMapping: ICONS, getIcon: () => 'tick', getSize: 8, sizeUnits: 'pixels', getColor: hex(C.verm),
        getPixelOffset: [6, -6], updateTriggers: {getPosition: d}}));
    }
    if (show.supers) {
      out.push(new IL({id: id('supers'), data: SUPERS, pickable: true, getPosition: o => o.p, iconAtlas: atlas, iconMapping: ICONS,
        getIcon: () => 'cart', getSize: 17, sizeUnits: 'pixels', getColor: () => fillColor(cy.mt_fill[d]), updateTriggers: {getColor: d}}));
      out.push(new IL({id: id('wh'), data: WH_D, pickable: true, getPosition: o => o.p, iconAtlas: atlas,
        iconMapping: ICONS, getIcon: () => 'pallet', getSize: 18, sizeUnits: 'pixels', getColor: hex('#c9d4e0')}));
    }
    // hub depots: diamond + number, ring = today's kirana fill, "2" = second drop, red X = failed
    const failPulse = 0.5 + 0.5 * Math.sin(S.t * 6);
    out.push(new SL({id: id('depring'), data: DEPOTS, getPosition: o => o.p, radiusUnits: 'pixels', getRadius: 17, stroked: true,
      filled: false, lineWidthUnits: 'pixels', getLineWidth: 3, getLineColor: o => cal.hub_failed[d * NH + o.h] > 0
        ? hex(C.verm, 120 + 135 * failPulse) : fillColor(hb.kir_fill[d * NH + o.h]),
      updateTriggers: {getLineColor: [d, Math.round(failPulse * 8)]}}));
    out.push(new IL({id: id('depots'), data: DEPOTS, pickable: true, getPosition: o => o.p, iconAtlas: atlas, iconMapping: ICONS,
      getIcon: () => 'diamond', getSize: 24, sizeUnits: 'pixels', getColor: o => hex(HUBC[o.h])}));
    // plant: hexagon, production ring, curd-spike badge (S4)
    const prodRatio = cy.production[d] / Math.max(1, cy.plan[d]);
    out.push(new SL({id: id('plantring'), data: ONE, getPosition: plant, radiusUnits: 'pixels', getRadius: 20, stroked: true,
      filled: false, lineWidthUnits: 'pixels', getLineWidth: 3 + (inW(w.ship, ph) && motion ? 2 * env(w.ship, ph) : 0),
      getLineColor: fillColor(prodRatio), updateTriggers: {getLineColor: d, getLineWidth: ph}}));
    out.push(new IL({id: id('plant'), data: PLANT_D, pickable: true, getPosition: o => o.p, iconAtlas: atlas,
      iconMapping: ICONS, getIcon: () => 'hex', getSize: 30, sizeUnits: 'pixels', getColor: hex('#e6edf5')}));
    const zl = !!(show.labels && S.view && S.view.zoom >= 11);
    const labels = memo(`lab${ri}|${d}|${zl}`, () => {
      const L = DEPOTS.map(o => ({p: o.p, t: String(o.h + 1), c: [10, 14, 20, 255], off: [0, 0], s: 12}));
      DEPOTS.forEach(o => {
        if (cal.second_hubs[d * NH + o.h] > 0) L.push({p: o.p, t: '2', c: hex(C.violet), off: [16, -14], s: 12});
        if (cal.hub_failed[d * NH + o.h] > 0) L.push({p: o.p, t: '✕', c: hex(C.verm), off: [0, 0], s: 26});
      });
      L.push({p: plant, t: 'PLANT', c: hex('#e6edf5'), off: [0, 26], s: 11});
      if ((META.events.curd_spike_weeks || []).includes(Math.floor(d / 7))) L.push({p: plant, t: 'CURD SPIKE', c: hex(C.gold), off: [0, -28], s: 11});
      if (zl) G.wards.forEach(wd => L.push({p: wd.centroid, t: wd.office, c: [200, 210, 225, 200], off: [0, 0], s: 10}));
      return L;
    });
    out.push(new TX({id: id('labels'), data: labels, getPosition: o => o.p, getText: o => o.t, getColor: o => o.c, getSize: o => o.s,
      sizeUnits: 'pixels', getPixelOffset: o => o.off, characterSet: 'auto', fontWeight: 700,
      fontFamily: '"Segoe UI", Roboto, Arial, sans-serif'}));
    return out;
  }

  // ------------------------------------------------------------------ Mumbai inset
  let inset = null;
  function initInset() {
    if (!glOk) return;
    const el = $('#insetmap'), cv = document.createElement('canvas'); el.appendChild(cv);
    const vp = new deck.WebMercatorViewport({width: 290, height: 150}).fitBounds([[72.82, 18.56], [73.86, 19.13]], {padding: 10});
    inset = new deck.Deck({canvas: cv, views: new deck.MapView({repeat: false}), controller: false,
      viewState: {longitude: vp.longitude, latitude: vp.latitude, zoom: vp.zoom, pitch: 0, bearing: 0}, layers: []});
  }
  function insetLayers() {
    const R = VIEWS[0].R, d = day(), ph = phase(), w = W(), cy = R.city, ct = ph * 1000, dd = dayData(R, 0, d);
    const flood = R.calendar.flood[d] > 0, out = [];
    out.push(new PL({id: 'old', data: OLD_D, getPath: p => p, getColor: [150, 160, 175, 160], widthMinPixels: 2}));
    out.push(new PL({id: 'exp', data: EXP_D, getPath: p => p, getColor: flood ? hex(C.verm) : hex('#8fb3d9'),
      widthMinPixels: flood ? 3 : 2.5, extensions: flood ? [DASH] : [], getDashArray: [4, 3], updateTriggers: {getColor: flood}}));
    if (!S.reduced) out.push(new TL({id: 'trucks', data: dd.trucks, getPath: o => o.path, getTimestamps: o => o.ts,
      getColor: o => o.color, getWidth: 5, widthUnits: 'pixels', capRounded: true, trailLength: 25, currentTime: ct}));
    const held = Math.min(24, Math.ceil(cy.mum_held[d] / PR.reefer_load - 1e-9)), broken = Math.min(28, Math.round(cy.reefers_broken[d]));
    const gate = G.plant;
    const stack = memo(`held${held}`, () => Array.from({length: held}, (_, j) => ({p: [gate[0] + 0.035 + 0.022 * (j % 6), gate[1] - 0.05 - 0.022 * Math.floor(j / 6)]})));
    out.push(new SL({id: 'held', data: stack, getPosition: o => o.p, radiusUnits: 'pixels', getRadius: 3.5, getFillColor: hex(C.sky)}));
    const park = memo(`brk${broken}`, () => Array.from({length: broken}, (_, j) => ({p: [gate[0] - 0.05 - 0.028 * (j % 7), gate[1] + 0.035 + 0.03 * Math.floor(j / 7)]})));
    out.push(new IL({id: 'broken', data: park, getPosition: o => o.p, iconAtlas: atlas, iconMapping: ICONS, getIcon: () => 'truck',
      getSize: 9, sizeUnits: 'pixels', getColor: [150, 160, 170, 220]}));
    const txt = memo(`itxt${flood}`, () => { const T = [{p: G.plant, t: 'Pune plant', o: [0, 12]}, {p: G.mumbai.point, t: 'Mumbai', o: [0, 12]}];
      if (flood) T.push({p: G.mumbai.expressway[Math.floor(G.mumbai.expressway.length / 2)], t: 'CUT', o: [0, -10], c: hex(C.verm)}); return T; });
    out.push(new TX({id: 'itxt', data: txt, getPosition: o => o.p, getText: o => o.t, getPixelOffset: o => o.o, getSize: 10,
      sizeUnits: 'pixels', getColor: o => o.c || [200, 210, 225, 230], fontWeight: 700, characterSet: 'auto',
      fontFamily: '"Segoe UI", Roboto, Arial, sans-serif', updateTriggers: {getText: flood}}));
    out.push(new SL({id: 'mum', data: ONE, getPosition: G.mumbai.point, radiusUnits: 'pixels', stroked: true, filled: true,
      getRadius: 6 + 4 * env(w.mum, ph), getFillColor: fillColor(cy.mum_fill[d]), getLineColor: [255, 255, 255, 200],
      lineWidthUnits: 'pixels', getLineWidth: 1, updateTriggers: {getRadius: ph, getFillColor: d}}));
    return out;
  }

  // ------------------------------------------------------------------ tooltips and selection
  function tooltip(v, info) {
    if (!info || !info.layer || info.object == null) return null;
    const R = v.R, d = day(), id = info.layer.id.replace(/-\d$/, ''), o = info.object;
    let h = '';
    if (id === 'shops') {
      const i = o.i, sh = R.shops, k = d * NS + i;
      h = `<b>Kirana ${i}</b> · ${G.wards[G.shops.ward[i]].office} · H${G.shops.hub[i] + 1} route ${G.shops.route[i]}<br>
        stock ${fmt(sh.stock_close[k], 1)} u · sold ${fmt(sh.sold_m[k] + sh.sold_a[k], 1)} / demand ${fmt(sh.dem_m[k] + sh.dem_a[k], 1)}<br>
        waste ${fmt(sh.waste[k], 1)} · caution k ${fmt(sh.caution[k], 3)}${sh.late[k] ? ' · <span style="color:#e69f00">late van</span>' : ''}`;
    } else if (id === 'depots') h = `<b>Hub H${o.h + 1}</b> · kirana fill ${pct(R.hubs.kir_fill[d * NH + o.h])}`;
    else if (id === 'darks') h = `<b>Dark store ${o.i}</b> · fill ${pct(dsFill(R, d, o.i))} · lost ${fmt(R.darks.lost[d * NDS + o.i], 1)} u`;
    else if (id === 'supers') h = `<b>Supermarket</b> (${o.office}) · aggregate of all 4 supermarkets: fill ${pct(R.city.mt_fill[d])}`;
    else if (id === 'wh') h = '<b>Warehouse</b> (aggregate stock for the 4 supermarkets)';
    else if (id === 'plant') h = `<b>Plant</b> · production ${fmt(R.city.production[d])} / plan ${fmt(R.city.plan[d])} u`;
    else if (id === 'wards') h = `<b>${G.wards[o.w].office}</b> · H${o.hub + 1} · cut ${fmt(wardCut(R, d, o.w), 1)} h · fill ${pct(R.wards.kir_fill[d * NW + o.w])}`;
    return h ? {html: h, className: 'deck-tooltip'} : null;
  }
  function pick(v, info) {
    if (!info || !info.layer) return;
    const id = info.layer.id.replace(/-\d$/, ''), o = info.object;
    const kinds = {shops: ['shop', o && o.i], depots: ['hub', o && o.h], darks: ['ds', o && o.i], wards: ['ward', o && o.w],
                   plant: ['plant', 0], wh: ['plant', 0], supers: ['plant', 0]};
    if (!kinds[id] || o == null) return;
    S.sel = {kind: kinds[id][0], id: kinds[id][1]};
    openTab('sel'); renderSel(true); S.dirty = true;
  }

  // ------------------------------------------------------------------ DOM: header, KPIs, banner, ribbon, households
  $('#scen').textContent = META.scenario;
  const badge = $('#badge'); badge.textContent = TH.badge; badge.style.color = TH.bc;
  $('#pols').textContent = RUNS.map(r => r.label).join(' vs ');
  const clockOf = ph => { const m = Math.floor((3 + ph * 20) * 60); return `${String(Math.floor(m / 60) % 24).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`; };
  const phaseName = ph => { const t = META.phase_table.filter(r => ph >= r.a && ph < r.b); return t.length ? t[t.length - 1].what : ''; };
  const cumLost = RUNS.map(R => { const c = new Float64Array(ND); let s = 0; for (let k = 0; k < ND; k++) { s += R.city.lost[k]; c[k] = s; } return c; });
  function kpiRow(R, d, lbl) {
    const cy = R.city, cal = R.calendar, g = R.goals;
    const chip = (n, v, extra = '', bad = false) => `<div class="kpi${bad ? ' bad' : ''}"><span>${n}</span><b>${v}</b>${extra}</div>`;
    const kf = cy.kir_fill[d];
    let s = `<div class="krow">${lbl ? `<span class="lbl">${lbl}</span>` : ''}` +
      chip('Kirana fill', pct(kf), `<i>7d ${pct(avg7(cy.kir_fill, d))}</i>`, kf < g.kir_fill_target) +
      chip('Dark stores', pct(cy.ds_fill[d], 0), '', cy.ds_fill[d] < g.ds_fill_target) +
      chip('Supermkts', pct(cy.mt_fill[d], 0), '', cy.mt_fill[d] < g.mt_fill_target) +
      chip('Mumbai', pct(cy.mum_fill[d], 0)) + chip('Waste today', pct(cy.waste_share[d])) +
      chip('Cash', '₹ ' + fmt(cy.cash[d] / 1e7, 2) + ' cr');
    const f = (on, c, t) => on ? `<span class="flag ${c}">${t}</span>` : '';
    const rescue = R.decisions.some(x => x.kind === 'Thursday' && x.rescue && d >= x.t && d < x.t + 4);
    s += f(cal.heat[d], 'heat', 'HEAT') + f(cal.festival[d], 'fest', 'FESTIVAL') + f(cal.flood[d], 'flood', 'FLOOD') +
      f(cal.crunch[d], 'crunch', 'REEFER CRUNCH') + f(rescue, 'rescue', 'THU RESCUE') + f(cal.kfirst[d], 'kfirst', 'KIRANAS FIRST') +
      f(cal.promo[d], 'promo', 'RIVAL PROMO') + f(cal.stress[d], 'stress', 'MILK STRESS');
    let failed = []; for (let h = 0; h < NH; h++) if (cal.hub_failed[d * NH + h] > 0) failed.push('H' + (h + 1));
    s += failed.length ? `<span class="flag fail">HUB ${failed.join(',')} FAILED</span>` : '';
    return s + '</div>';
  }
  function deltaRow(d) {
    const A = RUNS[0].city, B = RUNS[1].city;
    // shown value decides the sign: a difference that rounds to zero is "±0", not a coloured arrow
    const chip = (n, x, shown, unit, upGood) => { const z = shown === 0; const up = x > 0, good = upGood ? up : !up;
      const v = Math.abs(shown).toLocaleString('en-IN', {minimumFractionDigits: unit.dp, maximumFractionDigits: unit.dp});
      return `<div class="kpi delta ${z ? '' : (good ? 'up' : 'down')}"><span>${n}</span><b>${z ? '±0' : (up ? '▲ +' : '▼ −') + unit.pre + v}${unit.suf}</b></div>`; };
    const r = (x, dp) => { const m = 10 ** dp; const v = Math.round(x * m) / m; return Object.is(v, -0) ? 0 : v; };
    const dk = B.kir_fill[d] - A.kir_fill[d], dm = B.mum_fill[d] - A.mum_fill[d], dw = B.waste_share[d] - A.waste_share[d];
    const dl = cumLost[1][d] - cumLost[0][d], dc = B.cash[d] - A.cash[d];
    return `<div class="krow"><span class="lbl">B − A</span>` +
      chip('Kirana fill', dk, r(100 * dk, 1), {dp: 1, pre: '', suf: ' pp'}, true) +
      chip('Mumbai fill', dm, r(100 * dm, 1), {dp: 1, pre: '', suf: ' pp'}, true) +
      chip('Waste today', dw, r(100 * dw, 2), {dp: 2, pre: '', suf: ' pp'}, false) +
      chip('Cum. lost units', dl, r(dl, 0), {dp: 0, pre: '', suf: ''}, false) +
      chip('Cash', dc, r(dc / 1e7, 2), {dp: 2, pre: '₹ ', suf: ' cr'}, true) + '</div>';
  }
  function renderKpis(d) {
    $('#kpis').innerHTML = COMPARE ? kpiRow(RUNS[0], d, 'A · ' + RUNS[0].label) + kpiRow(RUNS[1], d, 'B · ' + RUNS[1].label) + deltaRow(d)
                                   : kpiRow(RUNS[0], d, '');
    $('#tl').classList.toggle('fest', RUNS[0].calendar.festival[d] > 0);
    $('#hh').classList.toggle('promo', RUNS[0].calendar.promo[d] > 0);
    $('#inset').classList.toggle('frost', RUNS[0].calendar.crunch[d] > 0);
    $('#shimmer').classList.toggle('on', RUNS[0].calendar.heat[d] > 0 && !S.reduced);
  }
  let bannerDay = -1;
  function banner(d, ph) {
    const el = $('#banner'), show = ph < 0.28;
    if (d !== bannerDay) {
      bannerDay = d;
      const ds = RUNS.map(R => R.decisions.find(x => x.t === d)).filter(Boolean);
      el.className = ''; el.innerHTML = '';
      if (ds.length) {
        el.innerHTML = ds.map((x, j) => (COMPARE ? `<span class="muted">${j ? 'B' : 'A'} · </span>` : '') + x.text).join('<br>');
        el.classList.add(ds.some(x => x.rescue) ? 'rescue' : (ds[0].kind === 'Thursday' ? 'passed' : 'mon'));
      }
    }
    el.classList.toggle('show', show && el.innerHTML !== '');
  }
  function renderInsetInfo(d) {
    const cy = RUNS[0].city, wk = Math.round(cy.reefers[d]), ctr = $('#reefctr');
    ctr.textContent = `reefers ${wk}/${PR.reefers}`; ctr.classList.toggle('low', wk < 20);
    $('#insetinfo').innerHTML = `shelf <b>${fmt(cy.mum_shelf[d])}</b> u · fill <b>${pct(cy.mum_fill[d])}</b> · route <b>${pct(cy.route[d], 0)}</b><br>` +
      `reefer <b>${fmt(cy.mum_go_cold[d])}</b> · ordinary <b>${fmt(cy.mum_go_ordinary[d])}</b> · held <b>${fmt(cy.mum_held[d])}</b> · wait <b>${fmt(cy.mum_wait_plant[d])}</b>`;
  }
  function renderHH(d) {
    const R = RUNS[0], hb = R.hubs;
    let s = '<div class="muted" style="margin-bottom:2px">households: <span style="color:#1fb5a5">loyal</span> · <span style="color:#56b4e9">apps</span> · <span style="color:#f28cc0">rival</span></div>';
    for (let h = 0; h < NH; h++) {
      const l = hb.loyal[d * NH + h], m = hb.migrant[d * NH + h], r = hb.rival[d * NH + h], t = Math.max(1, l + m + r);
      s += `<div class="hrow"><b style="color:${HUBC[h]};width:18px">H${h + 1}</b><div class="bar"><i style="width:${100 * l / t}%;background:#1fb5a5"></i>` +
        `<i style="width:${100 * m / t}%;background:#56b4e9"></i><i class="rv" style="width:${100 * r / t}%;background:#f28cc0"></i></div>` +
        `<span class="num" style="width:38px;text-align:right">${pct((m + r) / t, 1)}</span></div>`;
    }
    $('#hh').innerHTML = s;
  }
  function renderRibbon(d) {
    const cy = RUNS[0].city, W_ = $('#ribbon').clientWidth || 1000, H = 62;
    const ch = [['Kiranas', cy.kir_deliv[d], C.teal], ['Dark stores', cy.ds_deliv[d], C.cyan], ['Supermkts', cy.mt_deliv[d], '#c9d4e0'], ['Mumbai', cy.mum_arr[d], C.sky]];
    const tot = ch.reduce((a, c) => a + c[1], 0) || 1;
    const sold = cy.kir_sold[d] + cy.ds_sold[d] + cy.mt_sold[d] + cy.mum_sold[d];
    const box = (x, w, y, h, c, t, v) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${c}" fill-opacity=".18" stroke="${c}"/>` +
      (h < 24 ? `<text x="${x + 4}" y="${y + h - 5}" fill="#cfd8e3" font-size="10">${t} <tspan fill="#fff" font-weight="600" style="font-variant-numeric:tabular-nums">${v}</tspan></text>`
              : `<text x="${x + 5}" y="${y + 12}" fill="#cfd8e3" font-size="10">${t}</text><text x="${x + 5}" y="${y + 25}" fill="#fff" font-size="11" font-weight="600" style="font-variant-numeric:tabular-nums">${v}</text>`);
    const band = (x1, x2, y, wd, c) => `<line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${c}" stroke-opacity=".35" stroke-width="${wd}"/>` +
      (S.reduced ? '' : `<line class="stripe" x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${c}" stroke-width="${Math.max(1, wd / 3)}" stroke-dasharray="4 12"/>`);
    const u = W_ / 100;
    const pw = cy.powder_dried[d] - cy.powder_used[d];
    let s = `<svg viewBox="0 0 ${W_} ${H}" preserveAspectRatio="none">`;
    s += box(1 * u, 11 * u, 8, 30, '#e8f1ff', 'Milk collected', fmt(cy.milk[d]) + ' L');
    s += box(14 * u, 9 * u, 8, 30, C.gold, pw >= 0 ? 'Powder dried' : 'Powder used', fmt(Math.abs(pw), 1) + ' kg');
    s += box(25.5 * u, 11 * u, 8, 30, '#e6edf5', 'Production', fmt(cy.production[d]) + ' u');
    s += band(12 * u, 25.5 * u, 23, 8, '#e8f1ff');
    let x = 40 * u;
    ch.forEach(([n, v, c]) => { const wd = 10 * u; s += band(36.5 * u, x, 23, 1 + 9 * v / tot, c); s += box(x, wd, 8, 30, c, n, fmt(v)); x += wd + 1.2 * u; });
    const x2 = x + 1 * u;
    s += band(x - 1.2 * u, x2, 23, 8, '#e6edf5');
    const bw = (W_ - x2 - 4) / 2 - 2;
    s += box(x2, bw, 2, 18, C.teal, 'Sold', fmt(sold)); s += box(x2 + bw + 4, bw, 2, 18, C.verm, 'Wasted', fmt(cy.waste_total[d]));
    s += box(x2, bw, 24, 18, C.sky, 'Held', fmt(cy.mum_held[d]));
    s += box(x2 + bw + 4, bw, 24, 18, C.muted, 'Lost', fmt(cy.lost[d]));
    s += `<text x="${W_ - 4}" y="${H - 4}" text-anchor="end" fill="#7d8a99" font-size="9">today, model units (1 u = 10 packs) · ${COMPARE ? 'run A' : RUNS[0].label}</text></svg>`;
    $('#ribbon').innerHTML = s;
  }

  // ------------------------------------------------------------------ side panel
  function openTab(t) {
    document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === t));
    document.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.id === 'pane-' + t));
  }
  document.querySelectorAll('#tabs button').forEach(b => b.addEventListener('click', () => openTab(b.dataset.tab)));
  function renderLog() {
    const items = [];
    RUNS.forEach((R, ri) => R.decisions.forEach(x => items.push(Object.assign({ri}, x))));
    items.sort((a, b) => a.t - b.t || a.ri - b.ri);
    $('#pane-log').innerHTML = items.map(x => `<div class="dec ${x.kind === 'Monday' ? 'mon' : 'thu'}${x.rescue ? ' rescue' : ''}" data-t="${x.t}" data-wk="${Math.floor(x.t / 7)}">` +
      (COMPARE ? `<div class="run">${x.ri ? 'B' : 'A'} · ${RUNS[x.ri].label}</div>` : '') + `${x.kind === 'Monday' ? '◆' : (x.rescue ? '▲' : '·')} ${x.text}</div>`).join('');
    $('#pane-log').querySelectorAll('.dec').forEach(el => el.addEventListener('click', () => { S.t = +el.dataset.t + 0.001; S.dirty = true; }));
  }
  let logWeek = -1;
  function markLog(d) {
    const wk = Math.floor(d / 7); if (wk === logWeek) return; logWeek = wk;
    let first = null;
    $('#pane-log').querySelectorAll('.dec').forEach(el => { const on = +el.dataset.wk === wk; el.classList.toggle('cur', on); if (on && !first) first = el; });
    if (first && $('#pane-log').classList.contains('on')) first.scrollIntoView({block: 'nearest'});
  }
  // sparkline over the year with a playhead; compare mode overlays run B dashed
  function spark(title, series, opts = {}) {
    const W_ = 260, H = 34;
    const all = series.flatMap(s => Array.from(s.v)); let lo = opts.lo != null ? opts.lo : Math.min(...all), hi = opts.hi != null ? opts.hi : Math.max(...all);
    if (hi - lo < 1e-9) hi = lo + 1;
    const path = v => { let s = ''; for (let k = 0; k < v.length; k++) s += (k ? 'L' : 'M') + (k * W_ / (v.length - 1)).toFixed(1) + ',' + (H - 2 - (H - 4) * (v[k] - lo) / (hi - lo)).toFixed(1); return s; };
    const band = opts.band ? `<rect x="0" width="${W_}" y="${H - 2 - (H - 4) * (opts.band[1] - lo) / (hi - lo)}" height="${(H - 4) * (opts.band[1] - opts.band[0]) / (hi - lo)}" fill="#ffffff" fill-opacity=".05"/>` : '';
    const ticks = (opts.ticks || []).map(k => `<line x1="${k * W_ / (ND - 1)}" x2="${k * W_ / (ND - 1)}" y1="${H - 6}" y2="${H}" stroke="${C.amber}" stroke-width="1"/>`).join('');
    const lines = series.map((s, j) => `<path d="${path(s.v)}" fill="none" stroke="${s.c}" stroke-width="1.2" ${j ? 'stroke-dasharray="3 2"' : ''}/>`).join('');
    const vals = series.map(s => `<span class="sp-val" data-sp="${s.key || ''}">${fmt(s.v[day()], opts.dp == null ? 1 : opts.dp)}</span>`).join(' / ');
    return `<div class="sp"><div class="sp-t"><span>${title}</span><span>${vals}</span></div><svg viewBox="0 0 ${W_} ${H}" preserveAspectRatio="none">${band}${ticks}${lines}` +
      `<line class="ph" x1="0" x2="0" y1="0" y2="${H}" stroke="#fff" stroke-opacity=".6"/></svg></div>`;
  }
  const seriesOf = (get) => RUNS.map((R, j) => { const v = new Float32Array(ND); for (let k = 0; k < ND; k++) v[k] = get(R, k); return {v, c: j ? C.amber : C.teal}; });
  const tbl = rows => `<table>${rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join('')}</table>`;
  function renderSel(full) {
    const pane = $('#pane-sel'), d = day(), sel = S.sel;
    if (!sel) return;
    if (!full) { // day change: move playheads, refresh today table
      pane.querySelectorAll('svg .ph').forEach(l => { const x = d * 260 / (ND - 1); l.setAttribute('x1', x); l.setAttribute('x2', x); });
      const t = pane.querySelector('.today'); if (t) t.innerHTML = todayTable(sel, d);
      return;
    }
    let h = '';
    if (sel.kind === 'shop') {
      const i = sel.id, mu = G.shops.mean_units[i];
      h = `<h3>Kirana ${i}</h3>` + tbl([['Hub · ward · route', `H${G.shops.hub[i] + 1} · ${G.wards[G.shops.ward[i]].office} · ${G.shops.route[i]}`],
        ['Fridge (pouch volume)', fmt(G.shops.fridge[i], 0)], ['Battery backup', G.shops.battery[i] ? 'yes' : 'no'],
        ['Base caution k', fmt(G.shops.k_base[i], 3)], ['Mean units / day', `${fmt(mu, 1)} u = ${fmt(mu * PR.scale, 0)} real packs`]]) +
        `<div class="today"></div>` +
        spark('Stock at close (u)', seriesOf((R, k) => R.shops.stock_close[k * NS + i])) +
        spark('Sold (u)', seriesOf((R, k) => R.shops.sold_m[k * NS + i] + R.shops.sold_a[k * NS + i])) +
        spark('Demand (u)', seriesOf((R, k) => R.shops.dem_m[k * NS + i] + R.shops.dem_a[k * NS + i])) +
        spark('Waste incl. sour (u)', seriesOf((R, k) => R.shops.waste[k * NS + i])) +
        spark('Caution k (clip 1.0-2.5)', seriesOf((R, k) => R.shops.caution[k * NS + i]), {band: [1.0, 2.5], dp: 3,
          ticks: Array.from({length: ND}, (_, k) => k).filter(k => RUNS[0].shops.late[k * NS + i] > 0)});
    } else if (sel.kind === 'hub') {
      const hh = sel.id;
      h = `<h3 style="color:${HUBC[hh]}">Hub H${hh + 1} · report (U7)</h3><div class="today"></div>` +
        spark('Kirana fill', seriesOf((R, k) => R.hubs.kir_fill[k * NH + hh]), {dp: 3}) +
        spark('Caution (hub mean)', seriesOf((R, k) => R.hubs.caution[k * NH + hh]), {dp: 3}) +
        spark('Households lost (apps + rival)', seriesOf((R, k) => R.hubs.migrant[k * NH + hh] + R.hubs.rival[k * NH + hh]), {dp: 0});
    } else if (sel.kind === 'ward') {
      const w = sel.id;
      h = `<h3>${G.wards[w].office} (H${G.wards[w].hub_idx + 1})</h3><div class="today"></div>` +
        spark('Outage hours', seriesOf((R, k) => R.wards.cut_hours[k * NW + w])) + spark('Kirana fill', seriesOf((R, k) => R.wards.kir_fill[k * NW + w]), {dp: 3});
    } else if (sel.kind === 'ds') {
      const i = sel.id;
      h = `<h3>Dark store ${i} · ${G.wards[G.darks.ward[i]].office} (H${G.darks.hub[i] + 1})</h3><div class="today"></div>` +
        spark('Stock at close (u)', seriesOf((R, k) => R.darks.stock_close[k * NDS + i])) + spark('Sold (u)', seriesOf((R, k) => R.darks.sold[k * NDS + i])) +
        spark('Lost (u)', seriesOf((R, k) => R.darks.lost[k * NDS + i])) + spark('Waste (u)', seriesOf((R, k) => R.darks.waste[k * NDS + i])) +
        spark('Dead fridge hours', seriesOf((R, k) => R.darks.dead_hours[k * NDS + i]));
    } else if (sel.kind === 'plant') {
      h = `<h3>Plant</h3><div class="today"></div>` + spark('Milk collected (L)', seriesOf((R, k) => R.city.milk[k]), {dp: 0}) +
        spark('Powder stock (kg)', seriesOf((R, k) => R.city.powder[k]), {dp: 0}) + spark('Plant stock (u)', seriesOf((R, k) => R.city.plant_stock[k]), {dp: 0});
    } else if (sel.kind === 'mumbai') {
      h = `<h3>Mumbai</h3><div class="today"></div>` + spark('Mumbai fill', seriesOf((R, k) => R.city.mum_fill[k]), {dp: 3}) +
        spark('Working reefers', seriesOf((R, k) => R.city.reefers[k]), {dp: 0}) + spark('Held loads (u)', seriesOf((R, k) => R.city.mum_held[k]), {dp: 0});
    }
    if (COMPARE) h += `<p class="muted">Solid: A · ${RUNS[0].label}; dashed: B · ${RUNS[1].label}.</p>`;
    pane.innerHTML = `<div class="sel">${h}</div>`;
    renderSel(false);
  }
  function todayTable(sel, d) {
    const cols = RUNS.map((R, j) => ({R, j}));
    const row = (n, f) => `<tr><td>${n}</td>${cols.map(c => `<td>${f(c.R)}</td>`).join('')}</tr>`;
    const head = `<tr><td class="muted">${dayLabel(d)}</td>${cols.map(c => `<td class="muted">${COMPARE ? (c.j ? 'B' : 'A') : 'today'}</td>`).join('')}</tr>`;
    let r = '';
    if (sel.kind === 'shop') {
      const i = sel.id, k = d * NS + i;
      r = row('Stock open → close', R => `${fmt(stockOpen(R, d, i), 1)} → ${fmt(R.shops.stock_close[k], 1)}`) +
        row('Delivered dawn+late / 2nd', R => `${fmt(R.shops.deliv_m[k], 1)} / ${fmt(R.shops.deliv_after[k], 1)}`) +
        row('Refused (fridge full)', R => fmt(R.shops.refused[k], 1)) +
        row('Sold / demand am', R => `${fmt(R.shops.sold_m[k], 1)} / ${fmt(R.shops.dem_m[k], 1)}`) +
        row('Sold / demand pm', R => `${fmt(R.shops.sold_a[k], 1)} / ${fmt(R.shops.dem_a[k], 1)}`) +
        row('Spill to apps', R => fmt(R.shops.spill[k], 1)) + row('Waste (sour)', R => `${fmt(R.shops.waste[k], 1)} (${fmt(R.shops.sour[k], 1)})`) +
        row('Caution k · late van', R => `${fmt(R.shops.caution[k], 3)} · ${R.shops.late[k] ? 'late' : 'on time'}`) + row('Order tonight', R => fmt(R.shops.order[k], 1));
    } else if (sel.kind === 'hub') {
      const h = sel.id, k = d * NH + h;
      const m14 = (R, key) => { let s = 0, n = 0; for (let q = Math.max(0, d - 13); q <= d; q++) { s += R.hubs[key][q * NH + h]; n++; } return s / n; };
      const why = R => { if (R.calendar.hub_failed[k] > 0) return 'hub failed: no vans (U9)';
        if (R.calendar.second_hubs[k] <= 0) return 'no 2nd drop';
        return R.calendar.thursday[d] > 0 ? '2nd drop: Thursday rescue' : '2nd drop: Monday plan'; };
      let cutH = 0; for (let w = h * 3; w < h * 3 + 3; w++) cutH += R0().wards.cut_hours[d * NW + w];
      r = row('Kirana fill (14d)', R => `${pct(R.hubs.kir_fill[k])} (${pct(m14(R, 'kir_fill'))})`) +
        row('Sold / demand', R => `${fmt(R.hubs.kir_sold[k])} / ${fmt(R.hubs.kir_dem[k])}`) +
        row('Lost', R => fmt(R.hubs.kir_dem[k] - R.hubs.kir_sold[k])) + row('Stock at close', R => fmt(R.hubs.kir_stock[k])) +
        row('Waste (14d)', R => `${fmt(R.hubs.kir_waste[k], 1)} (${fmt(m14(R, 'kir_waste'), 1)})`) +
        row('Late routes', R => pct(R.hubs.late[k], 0)) + row('Fill share U8 (rationed)', R => `${pct(R.hubs.fill_share[k])}${R.hubs.rationed[k] > 0 ? ' · notice' : ''}`) +
        row('Caution mean', R => fmt(R.hubs.caution[k], 3)) + row('Shipped dawn / 2nd', R => `${fmt(R.hubs.shipped_dawn[k])} / ${fmt(R.hubs.shipped_after[k])}`) +
        row('Cut hours in its wards', () => fmt(cutH, 1)) + row('Dark-store fill', R => pct(R.hubs.ds_fill[k])) +
        row('Households L / A / R', R => `${fmt(R.hubs.loyal[k])} / ${fmt(R.hubs.migrant[k])} / ${fmt(R.hubs.rival[k])}`) +
        row('Brand decision today', why);
    } else if (sel.kind === 'ward') {
      const w = sel.id;
      const share = R => { let s = 0; for (let q = 0; q < NW; q++) s += R.wards.kir_waste[d * NW + q]; return s > 0 ? R.wards.kir_waste[d * NW + w] / s : 0; };
      r = row('Outage hours today', R => fmt(R.wards.cut_hours[d * NW + w], 1)) + row('Cut today', R => R.wards.cut[d * NW + w] ? 'yes' : 'no') +
        row('Kirana fill', R => pct(R.wards.kir_fill[d * NW + w])) +
        row('Waste share of city (G6)', R => { const s = share(R); return pct(s) + (s > 0.2 ? ' ⚠ > 20%' : ''); });
    } else if (sel.kind === 'ds') {
      const i = sel.id, k = d * NDS + i;
      r = row('Stock at close', R => fmt(R.darks.stock_close[k], 1)) + row('Drop dawn / after cut', R => `${fmt(R.darks.deliv_dawn[k], 1)} / ${fmt(R.darks.deliv_after[k], 1)}`) +
        row('Sold / demand', R => `${fmt(R.darks.sold[k], 1)} / ${fmt(R.darks.dem[k], 1)}`) + row('Lost', R => fmt(R.darks.lost[k], 1)) +
        row('Waste (sour)', R => `${fmt(R.darks.waste[k], 1)} (${fmt(R.darks.sour[k], 1)})`) + row('Dead fridge hours', R => fmt(R.darks.dead_hours[k], 1)) +
        row('Spill in from kiranas', R => fmt(R.darks.spill_in[k], 1));
    } else if (sel.kind === 'plant') {
      r = row('Milk collected / available', R => `${fmt(R.city.milk[d])} / ${fmt(R.city.milk_avail[d])} L`) +
        row('Powder stock (dried / used)', R => `${fmt(R.city.powder[d])} (${fmt(R.city.powder_dried[d], 1)} / ${fmt(R.city.powder_used[d], 1)})`) +
        META.products.map(p => row(`${p} production / plan`, R => `${fmt(R.city['production_' + p][d])} / ${fmt(R.city['plan_' + p][d])}`)).join('') +
        row('Plant stock · plant waste', R => `${fmt(R.city.plant_stock[d])} · ${fmt(R.city.plant_waste[d], 1)}`) +
        row('Warehouse intake (M1)', R => fmt(R.city.mt_take[d])) + row('Supermarket fill (aggregate of 4)', R => pct(R.city.mt_fill[d]));
      const R = R0(); r += `</table><div class="minibars">${META.products.map(p => { const v = R.city['production_' + p][d] / Math.max(1, R.city['plan_' + p][d]);
        return `<div><i style="height:${Math.round(34 * clamp(v, 0, 1.2) / 1.2)}px;background:${v < 0.98 ? C.amber : C.teal}"></i>${p} ${pct(v, 0)}</div>`; }).join('')}</div><table>`;
    } else if (sel.kind === 'mumbai') {
      r = row('Shelf stock', R => fmt(R.city.mum_shelf[d])) + row('Fill', R => pct(R.city.mum_fill[d])) +
        row('Households loyal / rival / loose', R => `${fmt(R.city.mum_loyal[d])} / ${fmt(R.city.mum_rival[d])} / ${fmt(R.city.mum_loose[d])}`) +
        row('Reefers working / broken', R => `${fmt(R.city.reefers[d])} / ${fmt(R.city.reefers_broken[d])}`) +
        row('Sent cold / ordinary', R => `${fmt(R.city.mum_go_cold[d])} / ${fmt(R.city.mum_go_ordinary[d])}`) +
        row('Held (flood) / waiting at plant', R => `${fmt(R.city.mum_held[d])} / ${fmt(R.city.mum_wait_plant[d])}`) +
        row('Held spoiled today', R => fmt(R.city.mum_held_spoil[d], 1)) + row('Route share', R => pct(R.city.route[d], 0));
    }
    return `<table>${head}${r}</table>`;
  }
  const R0 = () => RUNS[0];
  $('#inset').addEventListener('click', () => { S.sel = {kind: 'mumbai', id: 0}; openTab('sel'); renderSel(true); });

  function renderLayersPane() {
    const cb = (k, t) => `<label><input type="checkbox" data-k="${k}" ${S.show[k] ? 'checked' : ''}> ${t}</label>`;
    $('#pane-layers').innerHTML = `<div class="lay">` + cb('wards', 'Ward colour') +
      `<label>&nbsp;&nbsp;metric <select id="wm"><option value="fill">kirana fill</option><option value="waste">waste share</option>` +
      `<option value="cut">outage hours</option><option value="hh">households lost (hub)</option></select></label>` +
      cb('vans', 'Vans') + cb('routes', 'All route lines') + cb('flows', 'Plant flows and particles') + cb('shops', 'Kiranas') +
      cb('darks', 'Dark stores') + cb('supers', 'Supermarkets and warehouse') + cb('waste', 'Waste puffs') + cb('hatch', 'Failed-hub hatching') +
      cb('info', 'Order information lines') + cb('labels', 'Ward labels (zoom ≥ 11)') + cb('inset', 'Mumbai inset') +
      `<label><input type="checkbox" id="tiles"> Street tiles (online, CARTO)</label><div id="tilenote" class="muted"></div>` +
      `<label><input type="checkbox" id="rm" ${S.reduced ? 'checked' : ''}> Reduced motion</label>` +
      `<p class="muted">Keys: Space play/pause · ← → day · Shift+← → week · Home/End · 1-5 fly to hub · 0 whole city · F frame stats.</p></div>`;
    $('#wm').value = S.wardMetric;
    $('#pane-layers').querySelectorAll('input[data-k]').forEach(el => el.addEventListener('change', () => {
      S.show[el.dataset.k] = el.checked; if (el.dataset.k === 'info') S.infoUser = true;
      $('#inset').hidden = !S.show.inset; S.dirty = true; }));
    $('#wm').addEventListener('change', e => { S.wardMetric = e.target.value; S.dirty = true; });
    $('#rm').addEventListener('change', e => { S.reduced = e.target.checked; renderRibbon(day()); S.dirty = true; });
    $('#tiles').addEventListener('change', e => setTiles(e.target.checked));
  }
  function setTiles(on) {
    S.tiles = on;
    const note = $('#tilenote');
    for (const v of VIEWS) {
      if (!v.map) continue;
      if (!on) { v.map.setStyle(offlineStyle()); note.textContent = ''; continue; }
      let failed = false;
      const onErr = () => { if (failed) return; failed = true; v.map.setStyle(offlineStyle()); note.textContent = 'Street tiles unavailable (offline): using the ward map.'; $('#tiles').checked = false; };
      v.map.once('error', onErr);
      try { v.map.setStyle(TILE_STYLE); note.innerHTML = '© CARTO © OpenStreetMap contributors'; } catch (e) { onErr(); }
    }
  }
  function renderAbout() {
    const d1 = dateOf(ND - 1), d0 = dateOf(0);
    $('#pane-about').innerHTML = `<div class="about">
      <p><b>What is exact.</b> Every number on this page is an engine value for that day: shop sales, demand, stock, waste,
      caution and orders; van lateness and loads per route; dark-store, hub, plant and Mumbai quantities; power cuts per ward;
      Monday plans and Thursday reviews. Daily and per-tick quantities come from the engine's logs (seed ${META.seed}).</p>
      <p><b>What is schematic.</b> The timing <i>inside</i> a tick (where a van is at 06:12), the curved van routes, and the
      Pune-Mumbai corridor geometry.</p>
      <p><b>Positions are synthetic.</b> Shop, dark-store, supermarket, hub-depot, warehouse and plant positions are drawn, not
      real addresses (shops and dark stores are random points inside their ward). Ward outlines are real (DataMeet PMC wards).
      The 4 supermarket icons share the engine's single aggregate shelf.</p>
      <p><b>Scale.</b> ${META.scale_note}. Evaluation year: ${d0.toDateString()} – ${d1.toDateString()} (${ND} days, year 2 of a
      2-year run; year 1 is warm-up).</p>
      <p><b>Clock.</b> 1× = 4 s per simulated day. The day is split into the actor model's 19 ticks; at 4× and faster it collapses
      to dawn wave, midday cut, afternoon and close.</p>${META.mirror_note ? `<p><b>Parameters of this run.</b> ${escH(META.mirror_note)}</p>` : ''}</div>`;
  }
  // ------------------------------------------------------------------ diagnosis (live mirror only)
  // P.diagnosis = {source, days: [{d, situations: [{kind, severity, hubs, evidence}], plan, explanation: [..],
  // infeasible: [..], goals_off: [..]}]} sorted by d (day index of this view). All text is data: escaped.
  const DIAG = P.diagnosis || null;
  const escH = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  function renderDiag(d) {
    if (!DIAG) return;
    let cur = null;
    for (const x of (DIAG.days || [])) { if (x.d <= d) cur = x; else break; }
    const pane = $('#pane-diag');
    if (!cur) { pane.innerHTML = `<p class="muted">${escH(DIAG.source || 'Live mirror')}: no diagnosis before this day.</p>`; return; }
    const sev = v => v >= 0.8 ? C.verm : (v >= 0.5 ? C.amber : '#c9b458');
    const sit = (cur.situations || []).map(x => `<div style="margin:2px 0"><span style="color:${sev(+x.severity || 0)}">&#9679;</span> ` +
      `<b>${escH(x.kind)}</b>${x.hubs && x.hubs.length && x.hubs.length < 5 ? ' · ' + escH(x.hubs.join(', ')) : ''}` +
      `<br><span class="muted">${escH(x.evidence)}</span></div>`).join('') || '<p class="muted">Nothing unusual.</p>';
    const plan = cur.plan ? `<p><b>Plan (day ${cur.plan_day + 1}):</b> ${escH(cur.plan)}</p>` +
      (cur.explanation || []).map(x => `<div class="muted">- ${escH(x)}</div>`).join('') : '';
    const inf = (cur.infeasible || []).length ? `<p><b>Not reachable this week:</b></p>` +
      cur.infeasible.map(x => `<div class="muted">- ${escH(x)}</div>`).join('') : '';
    const off = (cur.goals_off || []).length ? `<p><b>Goals off track (twin's estimate):</b> ${escH(cur.goals_off.join(', '))}</p>` : '';
    pane.innerHTML = `<div class="about"><p class="muted">${escH(DIAG.source || 'Live mirror')} · as of day ${cur.d + 1}</p>` +
      `<p><b>Situation</b></p>${sit}${off}${plan}${inf}</div>`;
  }
  if (DIAG) {
    const b = document.querySelector('#tabs button[data-tab="diag"]');
    if (b) b.hidden = false;
    $('#pane-diag').hidden = false;
  }
  function renderLegend() {
    const sw = (svg, t) => `<div class="li"><svg width="22" height="14" viewBox="0 0 22 14">${svg}</svg><span>${t}</span></div>`;
    $('#legendbody').innerHTML =
      sw(`<circle cx="7" cy="7" r="5" fill="${C.teal}" stroke="#fff" stroke-width="1"/><circle cx="17" cy="7" r="4" fill="none" stroke="${C.verm}" stroke-width="1.5"/>`, 'kirana: fill teal→amber→vermilion; ring = caution; hollow = dead fridge') +
      sw(`<path d="M11 1 L20 7 L11 13 L2 7Z" fill="${HUBC[0]}"/>`, 'hub depot (number); ring = kirana fill; 2 = second drop; ✕ = failed') +
      sw(`<rect x="5" y="2" width="11" height="11" rx="3" fill="${C.cyan}"/>`, 'dark store (app); red corner = lost sales') +
      sw(`<rect x="5" y="2" width="11" height="11" fill="#c9d4e0"/>`, 'supermarket (aggregate of 4)') +
      sw(`<line x1="1" y1="7" x2="21" y2="7" stroke="${C.teal}" stroke-width="3"/>`, 'van on time') +
      sw(`<line x1="1" y1="7" x2="21" y2="7" stroke="${C.amber}" stroke-width="3" stroke-dasharray="3 2"/>`, 'van late (dashed)') +
      sw(`<line x1="1" y1="7" x2="21" y2="7" stroke="${C.violet}" stroke-width="3"/>`, 'second drop') +
      sw(`<line x1="1" y1="7" x2="21" y2="7" stroke="${C.pink}" stroke-width="1.5"/>`, 'spill to app') +
      sw(`<path d="M3 13 L19 1" stroke="${C.verm}" stroke-width="1.5"/>`, 'hatched = failed hub') +
      `<div class="muted" style="margin-top:3px">Positions are synthetic; ward outlines are real (DataMeet).</div>`;
  }

  // ------------------------------------------------------------------ timeline
  const tlc = $('#tlc');
  const BANDS = [['heat', C.amber, 'heat'], ['festival', C.gold, 'festival'], ['flood', C.sky, 'flood'], ['stress', C.muted, 'stress'],
                 ['promo', C.pink, 'promo'], ['crunch', '#9fe8f0', 'reefer crunch'], ['hub_failed', C.verm, 'hub failure']];
  let tlStatic = null;
  function drawTimelineStatic() {
    const dpr = window.devicePixelRatio || 1, Wc = tlc.clientWidth, Hc = tlc.clientHeight;
    if (!Wc) return;
    tlc.width = Wc * dpr; tlc.height = Hc * dpr;
    const off = document.createElement('canvas'); off.width = tlc.width; off.height = tlc.height;
    const g = off.getContext('2d'); g.scale(dpr, dpr);
    const L = 84, X = k => L + (Wc - L - 4) * k / ND, cal = RUNS[0].calendar, bh = 9;
    g.font = '9px "Segoe UI", sans-serif'; g.fillStyle = '#7d8a99'; g.textBaseline = 'alphabetic';
    BANDS.forEach(([key, col, name], r) => {
      const y = 1 + r * (bh + 1);
      g.fillStyle = '#7d8a99'; g.fillText(name, 2, y + bh - 0.5); g.fillStyle = '#18212e'; g.fillRect(L, y, Wc - L - 4, bh); g.fillStyle = col;
      for (let k = 0; k < ND; k++) {
        const on = key === 'hub_failed' ? [0, 1, 2, 3, 4].some(h => cal.hub_failed[k * NH + h] > 0) : cal[key][k] > 0;
        if (on) g.fillRect(X(k), y, Math.max(1, X(k + 1) - X(k)), bh);
      }
      g.fillStyle = '#7d8a99';
    });
    // decision ticks: one row per run (▲ Thursday rescue, ◆ Monday plan change)
    RUNS.forEach((R, j) => {
      const y = 1 + BANDS.length * (bh + 1) + 7 + j * 11;
      g.fillStyle = '#7d8a99'; g.fillText(COMPARE ? (j ? 'B ' : 'A ') + R.label : 'decisions', 2, y + 3);
      let prev = null;
      R.decisions.forEach(x => {
        const cx = X(x.t + 0.5);
        if (x.kind === 'Thursday' && x.rescue) { g.fillStyle = C.verm; g.beginPath(); g.moveTo(cx, y - 4); g.lineTo(cx + 3.5, y + 3); g.lineTo(cx - 3.5, y + 3); g.fill(); }
        if (x.kind === 'Monday') { const a = JSON.stringify(x.a); if (prev !== null && a !== prev) { g.fillStyle = C.sky; g.beginPath(); g.moveTo(cx, y - 4); g.lineTo(cx + 3.5, y); g.lineTo(cx, y + 4); g.lineTo(cx - 3.5, y); g.fill(); } prev = a; }
      });
    });
    // kirana-fill sparkline (7-day) under the bands
    const y0 = Hc - 2, hS = 16;
    g.fillStyle = '#7d8a99'; g.fillText('kirana fill', 2, y0 - 4);
    RUNS.forEach((R, j) => {
      g.strokeStyle = j ? C.amber : C.teal; g.lineWidth = 1; g.setLineDash(j ? [3, 2] : []); g.beginPath();
      for (let k = 0; k < ND; k++) { const v = clamp((avg7(R.city.kir_fill, k) - 0.8) / 0.2, 0, 1); const y = y0 - hS * v; k ? g.lineTo(X(k + 0.5), y) : g.moveTo(X(k + 0.5), y); }
      g.stroke();
    });
    g.setLineDash([2, 3]); g.strokeStyle = '#7d8a99'; g.beginPath(); const yt = y0 - hS * (0.92 - 0.8) / 0.2; g.moveTo(L, yt); g.lineTo(Wc - 4, yt); g.stroke(); g.setLineDash([]);
    tlStatic = {off, L, Wc, Hc, dpr};
  }
  function drawTimeline() {
    if (!tlStatic) drawTimelineStatic(); if (!tlStatic) return;
    const g = tlc.getContext('2d'), {off, L, Wc, Hc, dpr} = tlStatic;
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, tlc.width, tlc.height); g.drawImage(off, 0, 0);
    g.scale(dpr, dpr);
    const x = L + (Wc - L - 4) * S.t / ND;
    g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, Hc); g.stroke();
  }
  const scrub = e => { if (!tlStatic) return; const r = tlc.getBoundingClientRect(); const k = (e.clientX - r.left - tlStatic.L) / (tlStatic.Wc - tlStatic.L - 4) * ND;
    S.t = clamp(Math.floor(k), 0, ND - 1) + 0.001; S.dirty = true; };
  let drag = false;
  tlc.addEventListener('pointerdown', e => { drag = true; tlc.setPointerCapture(e.pointerId); scrub(e); });
  tlc.addEventListener('pointermove', e => { if (drag) scrub(e); });
  tlc.addEventListener('pointerup', () => { drag = false; });

  // ------------------------------------------------------------------ controls, keyboard
  const SPEEDS = [0.5, 1, 2, 4, 8];
  $('#speeds').innerHTML = SPEEDS.map(s => `<button data-s="${s}" class="${s === 1 ? 'on' : ''}">${s}×</button>`).join('');
  const setSpeed = s => { S.speed = s; document.querySelectorAll('#speeds button').forEach(b => b.classList.toggle('on', +b.dataset.s === s));
    if (!S.infoUser) S.show.info = false; S.dirty = true; };
  document.querySelectorAll('#speeds button').forEach(b => b.addEventListener('click', () => setSpeed(+b.dataset.s)));
  const setPlay = on => { S.playing = on; $('#b-play').textContent = on ? '❚❚' : '▶'; };
  $('#b-play').addEventListener('click', () => setPlay(!S.playing));
  const step = n => { S.t = clamp(Math.floor(S.t) + n, 0, ND - 1) + 0.001; S.dirty = true; };
  $('#b-prev').addEventListener('click', () => step(-7));
  $('#b-next').addEventListener('click', () => step(7));
  function hubView(h) {
    const a = G.wards.filter(w => w.hub_idx === h).flatMap(w => w.rings.flat());
    const el = VIEWS[0].wrap, vp = new deck.WebMercatorViewport({width: Math.max(200, el.clientWidth), height: Math.max(200, el.clientHeight)})
      .fitBounds([[Math.min(...a.map(p => p[0])), Math.min(...a.map(p => p[1]))], [Math.max(...a.map(p => p[0])), Math.max(...a.map(p => p[1]))]], {padding: 30});
    return {longitude: vp.longitude, latitude: vp.latitude, zoom: vp.zoom};
  }
  window.addEventListener('keydown', e => {
    if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    const k = e.key;
    if (k === ' ') { setPlay(!S.playing); e.preventDefault(); }
    else if (k === 'ArrowRight') { step(e.shiftKey ? 7 : 1); e.preventDefault(); }
    else if (k === 'ArrowLeft') { step(e.shiftKey ? -7 : -1); e.preventDefault(); }
    else if (k === 'Home') { S.t = 0.001; S.dirty = true; }
    else if (k === 'End') { S.t = ND - 1 + 0.001; S.dirty = true; }
    else if (k >= '1' && k <= '5' && S.view) flyTo(hubView(+k - 1));
    else if (k === '0' && S.view) flyTo(Object.assign(fitView(VIEWS[0].wrap)));
    else if (k === 'f' || k === 'F') { S.stats = !S.stats; $('#stats').hidden = !S.stats; }
  });

  // ------------------------------------------------------------------ weather overlay (rain on flood days)
  const fx = $('#fx'), fg = fx.getContext('2d');
  const drops = Array.from({length: 160}, (_, i) => ({x: rnd(i, 1), y: rnd(i, 2), s: 0.6 + rnd(i, 3)}));
  function drawFx(d) {
    const w = fx.clientWidth, h = fx.clientHeight;
    if (fx.width !== w || fx.height !== h) { fx.width = w; fx.height = h; }
    fg.clearRect(0, 0, w, h);
    if (S.reduced || !RUNS[0].calendar.flood[d]) return;
    fg.strokeStyle = 'rgba(150,190,230,0.35)'; fg.lineWidth = 1; fg.beginPath();
    const tt = performance.now() / 1000;
    for (const p of drops) { const y = ((p.y + tt * 0.6 * p.s) % 1) * h, x = ((p.x + tt * 0.08) % 1) * w; fg.moveTo(x, y); fg.lineTo(x - 4, y + 14 * p.s); }
    fg.stroke();
  }

  // ------------------------------------------------------------------ frame loop
  let last = performance.now(), frames = 0, fpsT = last, fps = 0;
  function onDay(d) {
    renderKpis(d); renderInsetInfo(d); renderHH(d); renderRibbon(d); markLog(d); renderDiag(d);
    if (S.sel) renderSel(false);
    $('#tlday').textContent = `day ${d + 1} / ${ND}`;
  }
  function frame(now) {
    const dt = Math.min(100, now - last); last = now;
    const visible = hasSize();
    if (visible && S.ready && S.playing) {
      S.t += dt / 4000 * S.speed;
      if (S.t >= ND) { S.t = ND - 1e-4; setPlay(false); }
      S.dirty = true;
    }
    const d = day(), ph = phase();
    if (d !== S.lastDay) { S.lastDay = d; onDay(d); }
    $('#clock').textContent = `${dayLabel(d)} · ${clockOf(ph)} ${phaseName(ph)}`;
    banner(d, ph);
    if (visible && S.ready && (S.dirty || S.playing)) {
      for (const v of VIEWS) if (v.deck) v.deck.setProps({layers: layers(v)});
      if (inset && S.show.inset) inset.setProps({layers: insetLayers()});
      drawTimeline();
      S.dirty = false;
    }
    drawFx(d);
    frames++;
    if (now - fpsT > 500) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now;
      if (S.stats) { const n = VIEWS.reduce((a, v) => a + (v.deck && v.deck.props.layers ? v.deck.props.layers.length : 0), 0);
        const m = VIEWS[0].deck && VIEWS[0].deck.metrics ? VIEWS[0].deck.metrics : {};
        $('#stats').textContent = `fps ${fps.toFixed(0)} (deck ${m.fps ? m.fps.toFixed(0) : '–'})\nlayers ${n}\nmoving ${movingCount()}\nspeed ${S.speed}×`; } }
    window.__liveFps = fps;
    requestAnimationFrame(frame);
  }
  const movingCount = () => { const d = day(); return VIEWS.reduce((a, v) => { const dd = dayData(v.R, v.ri, d); return a + dd.vans.length + dd.late.length + dd.flows.length + dd.trucks.length; }, 0); };

  // ------------------------------------------------------------------ start (only once the container has a size)
  renderLog(); renderLayersPane(); renderAbout(); renderLegend();
  // Streamlit renders hidden tabs at zero width: the iframe's own viewport is the test
  const hasSize = () => window.innerWidth > 0 && VIEWS[0].wrap.clientWidth > 0 && VIEWS[0].wrap.clientHeight > 0;
  function start() {
    if (S.started) return;
    if (!hasSize()) return;
    S.started = true;
    initMaps(); initInset();
    S.ready = true; S.dirty = true; S.lastDay = -1;
    if (!glOk) window.__liveReady = true;
  }
  window.addEventListener('resize', () => { if (!S.started) start(); });
  const ro = new ResizeObserver(() => {
    if (!S.started) start();
    for (const v of VIEWS) { if (v.map) v.map.resize(); if (v.deck) v.deck.setProps({width: '100%', height: '100%'}); }
    tlStatic = null; S.dirty = true; if (S.lastDay >= 0) renderRibbon(day());
  });
  ro.observe($('#maps')); ro.observe(tlc);
  window.__live = {S, RUNS, META, G, VIEWS, layers, insetLayers, dayData, setSpeed, setPlay, step, seek: d => { S.t = d + 0.001; S.dirty = true; }, setPhase: p => { S.t = Math.floor(S.t) + p; S.dirty = true; }};
  start();
  requestAnimationFrame(frame);
})().catch(err => {
  const el = document.createElement('pre');
  el.style.cssText = 'position:fixed;inset:20px;background:#200;color:#fbb;padding:12px;z-index:99;white-space:pre-wrap';
  el.textContent = 'Live city failed to start: ' + (err && err.stack || err);
  document.body.appendChild(el);
  window.__liveError = String(err && err.stack || err);
});
