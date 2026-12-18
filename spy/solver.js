// Boat fix solver: resection of each photo from map landmarks, then ray intersection.
// Map coordinates are metres: X east, Y south (image axes of the CTB map, north up).
// A photo tap is only its horizontal pixel position u (0 = left edge).
(function (root) {
  'use strict';
  var PX_PER_M = 5.66;
  var PRIOR_PX = 25; // px of landmark miss that one sigma of camera-position error costs // CTB@2x.png: 1:1000 scale bar spans 566 px per 100 m

  function wrap(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }
  // compass bearing (radians, clockwise from north) from (cx,cy) to (x,y)
  function bearing(cx, cy, x, y) { return Math.atan2(x - cx, -(y - cy)); }

  // p = [cx, cy, heading, ln f]
  function predict(p, pr, half) {
    // standing on a landmark makes its direction meaningless, and the fit would use that to drop it
    if (Math.hypot(pr.X - p[0], pr.Y - p[1]) < 10) return null;
    var d = wrap(bearing(p[0], p[1], pr.X, pr.Y) - p[2]);
    if (Math.abs(d) > 1.4) return null; // behind or beside the camera
    return half + Math.exp(p[3]) * Math.tan(d);
  }
  // prior: optional known camera position {x, y, sigma (m), w (px per sigma)}: a phone's GPS, or
  // where the photographer says they stood. Two soft residuals, in the same px units as the taps.
  function residuals(p, pairs, half, prior) {
    var out = [];
    for (var i = 0; i < pairs.length; i++) {
      var v = predict(p, pairs[i], half);
      out.push(v === null ? 1e4 : v - pairs[i].u);
    }
    if (prior) { out.push((p[0] - prior.x) / prior.sigma * prior.w); out.push((p[1] - prior.y) / prior.sigma * prior.w); }
    return out;
  }
  function sumsq(r) { var s = 0; for (var i = 0; i < r.length; i++) s += r[i] * r[i]; return s; }

  function solveLin(A, b) {
    var n = b.length, M = A.map(function (row, i) { return row.concat([b[i]]); });
    for (var c = 0; c < n; c++) {
      var piv = c;
      for (var r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
      if (Math.abs(M[piv][c]) < 1e-14) return null;
      var t = M[c]; M[c] = M[piv]; M[piv] = t;
      for (var r2 = 0; r2 < n; r2++) {
        if (r2 === c) continue;
        var k = M[r2][c] / M[c][c];
        for (var j = c; j <= n; j++) M[r2][j] -= k * M[c][j];
      }
    }
    return M.map(function (row, i) { return row[n] / row[i]; });
  }

  var STEP = [0.05, 0.05, 1e-4, 1e-4];
  function lm(p0, pairs, half, free, iters, prior) {
    var p = p0.slice(), lam = 1e-2, r = residuals(p, pairs, half, prior), c = sumsq(r);
    for (var it = 0; it < iters; it++) {
      var n = free.length, J = r.map(function () { return []; });
      for (var a = 0; a < n; a++) {
        var k = free[a], q = p.slice(); q[k] += STEP[k];
        var rq = residuals(q, pairs, half, prior);
        for (var i = 0; i < r.length; i++) J[i].push((rq[i] - r[i]) / STEP[k]);
      }
      var A = [], g = [];
      for (a = 0; a < n; a++) { A.push(new Array(n).fill(0)); g.push(0); }
      for (i = 0; i < r.length; i++) for (a = 0; a < n; a++) {
        g[a] -= J[i][a] * r[i];
        for (var b = 0; b < n; b++) A[a][b] += J[i][a] * J[i][b];
      }
      var improved = false;
      for (var tries = 0; tries < 8; tries++) {
        var Md = A.map(function (row, x) { return row.map(function (v, y) { return x === y ? v * (1 + lam) + 1e-9 : v; }); });
        var dx = solveLin(Md, g);
        if (!dx) { lam *= 10; continue; }
        var q2 = p.slice();
        for (a = 0; a < n; a++) q2[free[a]] += dx[a];
        var r2 = residuals(q2, pairs, half, prior), c2 = sumsq(r2);
        if (c2 < c) { p = q2; r = r2; c = c2; lam = Math.max(lam / 3, 1e-7); improved = true; break; }
        lam *= 10;
      }
      if (!improved || c < 1e-9) break;
    }
    return { p: p, cost: c, r: r };
  }

  function circMean(angles) {
    var s = 0, c = 0;
    angles.forEach(function (a) { s += Math.sin(a); c += Math.cos(a); });
    return Math.atan2(s, c);
  }

  // pairs: [{u, X, Y}], W photo width px, opts: {fixedF, bounds:{x0,x1,y0,y1}, grid, pos:{x,y,sigma}}
  function fitCamera(pairs, W, opts) {
    opts = opts || {};
    var half = W / 2, fixed = opts.fixedF > 0;
    if (opts.pos) return fitWithPos(pairs, W, opts);
    var need = fixed ? 3 : 4;
    if (pairs.length < need) return { error: 'Need at least ' + need + ' landmarks' + (fixed ? '' : ' (or 3 with a known zoom)') + '.' };
    var B = opts.bounds || { x0: 0, x1: 893, y0: 0, y1: 616 }, step = opts.grid || 20;
    var f0 = fixed ? opts.fixedF : W * 1.2;
    var cands = [];
    for (var x = B.x0; x <= B.x1; x += step) for (var y = B.y0; y <= B.y1; y += step) {
      var near = pairs.some(function (pr) { return Math.hypot(pr.X - x, pr.Y - y) < 15; });
      if (near) continue;
      var th = circMean(pairs.map(function (pr) { return bearing(x, y, pr.X, pr.Y); }));
      var res = lm([x, y, th, Math.log(f0)], pairs, half, fixed ? [2] : [2, 3], 12);
      cands.push(res);
    }
    cands.sort(function (a, b) { return a.cost - b.cost; });
    var free = fixed ? [0, 1, 2] : [0, 1, 2, 3], sols = [];
    cands.slice(0, 14).forEach(function (c) {
      var s = lm(c.p, pairs, half, free, 80);
      if (s.p[0] < B.x0 - 50 || s.p[0] > B.x1 + 50 || s.p[1] < B.y0 - 50 || s.p[1] > B.y1 + 50) return;
      if (Math.exp(s.p[3]) < W * 0.25 || Math.exp(s.p[3]) > W * 12) return; // 0.5x ultrawide is ~0.37 W
      sols.push(s);
    });
    if (!sols.length) return { error: 'No camera position fits these points. Check the landmark matches.' };
    sols.sort(function (a, b) { return a.cost - b.cost; });
    var best = sols[0];
    var rms = Math.sqrt(best.cost / pairs.length);
    // a different position that fits nearly as well = ambiguous geometry
    var alt = sols.filter(function (s) {
      return Math.hypot(s.p[0] - best.p[0], s.p[1] - best.p[1]) > 15 && Math.sqrt(s.cost / pairs.length) < Math.max(4, rms * 2);
    })[0] || null;
    return {
      p: best.p, x: best.p[0], y: best.p[1], heading: best.p[2], f: Math.exp(best.p[3]),
      rms: rms, residuals: best.r, dof: pairs.length - free.length, alt: alt ? { x: alt.p[0], y: alt.p[1] } : null,
      fixedF: fixed, W: W
    };
  }

  // Camera position known to +-sigma: heading (and f) come from the landmarks, position is refined.
  // Needs 2 landmarks, or 1 with a known zoom.
  function fitWithPos(pairs, W, opts) {
    var half = W / 2, fixed = opts.fixedF > 0, need = fixed ? 1 : 2;
    if (pairs.length < need) return { error: 'Need at least ' + need + ' landmark' + (need > 1 ? 's' : '') + (fixed ? '' : ' (or 1 with a known zoom)') + '.' };
    // 18 Dec 2026: the prior was soft (2.5 px per sigma) and, with the zoom unknown, the fit slid the camera
    // 100-230 m back along the view (further back + more zoom fits the same landmarks) on 5 of the owner's
    // 25 test photos. Now 1 sigma off costs as much as a 25 px landmark miss, so a tap or GPS fix holds.
    var prior = { x: opts.pos.x, y: opts.pos.y, sigma: opts.pos.sigma, w: PRIOR_PX * W / 1600 };
    var f0 = fixed ? opts.fixedF : W * 1.2, best = null;
    // a few starting zooms, since with 2 landmarks heading and f trade off
    (fixed ? [f0] : [W * 0.4, W * 0.8, W * 1.2, W * 2, W * 3.5, W * 6]).forEach(function (fs) {
      var th = circMean(pairs.map(function (pr) { return bearing(prior.x, prior.y, pr.X, pr.Y); }));
      var a = lm([prior.x, prior.y, th, Math.log(fs)], pairs, half, fixed ? [2] : [2, 3], 20, prior);
      var s = lm(a.p, pairs, half, fixed ? [0, 1, 2] : [0, 1, 2, 3], 80, prior);
      if (Math.exp(s.p[3]) < W * 0.25 || Math.exp(s.p[3]) > W * 12) return;
      if (!best || s.cost < best.cost) best = s;
    });
    if (!best) return { error: 'No camera heading fits these landmarks from that position.' };
    var rr = best.r.slice(0, pairs.length), rms = Math.sqrt(sumsq(rr) / pairs.length);
    return {
      p: best.p, x: best.p[0], y: best.p[1], heading: best.p[2], f: Math.exp(best.p[3]),
      rms: rms, residuals: rr, dof: pairs.length + 2 - (fixed ? 3 : 4), alt: null, fixedF: fixed, W: W, pos: opts.pos
    };
  }

  function rayBearing(sol, uBoat) {
    return wrap(sol.heading + Math.atan((uBoat - sol.W / 2) / sol.f));
  }

  function gauss() {
    var u = 1 - Math.random(), v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // Monte Carlo: tap error sigmaPx on the photo, map error sigmaM on landmarks
  function sampleRays(pairs, sol, uBoat, n, sigmaPx, sigmaM) {
    var out = [], half = sol.W / 2, free = sol.fixedF ? [0, 1, 2] : [0, 1, 2, 3];
    for (var k = 0; k < n; k++) {
      var pp = pairs.map(function (pr) {
        return { u: pr.u + gauss() * sigmaPx, X: pr.X + gauss() * sigmaM, Y: pr.Y + gauss() * sigmaM };
      });
      // a GPS fix is off by one unknown offset per photo: sample it
      var prior = sol.pos ? { x: sol.pos.x + gauss() * sol.pos.sigma, y: sol.pos.y + gauss() * sol.pos.sigma, sigma: sol.pos.sigma, w: PRIOR_PX * sol.W / 1600 } : null;
      var s = lm(sol.p, pp, half, free, 40, prior);
      var f = Math.exp(s.p[3]);
      var ub = uBoat + gauss() * sigmaPx;
      out.push({ x: s.p[0], y: s.p[1], b: wrap(s.p[2] + Math.atan((ub - half) / f)) });
    }
    return out;
  }

  // two rays (from (x,y) along compass bearing b); returns point and ranges, or null
  function intersect(r1, r2) {
    var d1x = Math.sin(r1.b), d1y = -Math.cos(r1.b), d2x = Math.sin(r2.b), d2y = -Math.cos(r2.b);
    var den = d1x * d2y - d1y * d2x;
    if (Math.abs(den) < 1e-6) return null;
    var dx = r2.x - r1.x, dy = r2.y - r1.y;
    var t1 = (dx * d2y - dy * d2x) / den, t2 = (dx * d1y - dy * d1x) / den;
    if (t1 <= 0 || t2 <= 0) return null;
    return { x: r1.x + t1 * d1x, y: r1.y + t1 * d1y, t1: t1, t2: t2 };
  }

  var api = { PX_PER_M: PX_PER_M, bearing: bearing, wrap: wrap, fitCamera: fitCamera, rayBearing: rayBearing,
    sampleRays: sampleRays, intersect: intersect, predict: predict };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BoatFix = api;
})(this);
