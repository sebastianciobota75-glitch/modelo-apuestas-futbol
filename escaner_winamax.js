// Escáner de cuotas de Winamax (se ejecuta en una pestaña de winamax.es).
// 1) Ajusta goles esperados (λ local, μ visitante) a las cuotas PRINCIPALES de Winamax sin margen
//    (1X2 y más/menos 2,5), que son las más eficientes.
// 2) Con esa matriz Dixon-Coles calcula la probabilidad justa de cada mercado que depende solo del
//    marcador final (doble oportunidad, totales, hándicaps, portería a cero, combinados, etc.).
// 3) "Error de cuota": cuota de Winamax por encima de su cuota justa (EV > umbral). Es una
//    inconsistencia entre mercados de la propia casa; el modelo Poisson también se equivoca, así que
//    un EV de 5-10 % es "a revisar" y >10 % "probable error".
// 4) Candidatas (regla 4/12): cuota >= 1,20, EV > ev_min (se pierde solo lo apostado).

// Uso: definir window.__partidos = [[div, matchId, fechaISO, local, visitante], ...] y window.__FULL
// = {matchId: [{t, s, o: [[label, cuota], ...]}]}; luego evaluar este archivo. Devuelve {errores, candidatas}.
window.__escanear = (opc = {}) => {
  const EV_ERROR = opc.ev_error ?? 0.05, EV_MIN = opc.ev_min ?? 0.02, CUOTA_MIN = opc.cuota_min ?? 1.20;
  const MAXG = 10, RHO = -0.08;
  const fact = [1]; for (let i = 1; i <= MAXG; i++) fact[i] = fact[i - 1] * i;
  function matriz(l, m) {
    const M = [];
    let s = 0;
    for (let h = 0; h <= MAXG; h++) { M[h] = []; for (let a = 0; a <= MAXG; a++) {
      let p = Math.exp(-l) * l ** h / fact[h] * Math.exp(-m) * m ** a / fact[a];
      if (h === 0 && a === 0) p *= 1 - l * m * RHO; else if (h === 0 && a === 1) p *= 1 + l * RHO;
      else if (h === 1 && a === 0) p *= 1 + m * RHO; else if (h === 1 && a === 1) p *= 1 - RHO;
      M[h][a] = p; s += p; } }
    for (const r of M) for (let a = 0; a <= MAXG; a++) r[a] /= s;
    return M;
  }
  // P(el local / visitante llega a ir 2 arriba en algún momento | marcador final), caminos equiprobables
  const lead2 = {};
  function pLead(h, a) {
    const k = h + ',' + a; if (lead2[k]) return lead2[k];
    const tot = {}, okL = {}, okV = {};
    // dp sobre caminos que NO han tocado +2 (local) / -2 (visitante)
    const f = (cond) => { const D = []; for (let i = 0; i <= h; i++) { D[i] = []; for (let j = 0; j <= a; j++) {
      if (!cond(i - j)) { D[i][j] = 0; continue; }
      D[i][j] = (i === 0 && j === 0) ? 1 : ((i > 0 ? D[i - 1][j] : 0) + (j > 0 ? D[i][j - 1] : 0)); } } return D[h][a]; };
    const all = f(() => true), noL = f(d => d < 2), noV = f(d => d > -2);
    return (lead2[k] = [1 - noL / all, 1 - noV / all]);
  }
  function resumen(M) {
    let p1 = 0, px = 0, p2 = 0, o25 = 0;
    for (let h = 0; h <= MAXG; h++) for (let a = 0; a <= MAXG; a++) {
      const p = M[h][a]; if (h > a) p1 += p; else if (h === a) px += p; else p2 += p; if (h + a > 2.5) o25 += p; }
    return [p1, px, p2, o25];
  }
  function ajustar(t1, tx, t2, to) {
    let best = [1.4, 1.1], be = 1e9;
    const err = (l, m) => { const [a, b, c, d] = resumen(matriz(l, m));
      return (a - t1) ** 2 + (b - tx) ** 2 + (c - t2) ** 2 + (to == null ? 0 : 0.5 * (d - to) ** 2); };
    for (let step of [0.2, 0.05, 0.01]) {
      const [l0, m0] = best;
      for (let l = Math.max(0.05, l0 - 10 * step); l <= l0 + 10 * step; l += step)
        for (let m = Math.max(0.05, m0 - 10 * step); m <= m0 + 10 * step; m += step) {
          const e = err(l, m); if (e < be) { be = e; best = [l, m]; } }
    }
    return best;
  }
  const num = s => parseFloat(String(s).replace(',', '.'));
  const norm = s => s.normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase().replace(/[^a-z ]/g, ' ');
  let CUR = null; // alias del partido actual: nombre completo y nombre corto de Winamax
  function cual(txt, H, A) { // ¿el texto nombra al local o al visitante?
    const hs = CUR ? CUR.H : [H], as = CUR ? CUR.A : [A];
    const inH = hs.some(n => txt.includes(n)), inA = as.some(n => txt.includes(n));
    if (inH && !inA) return 'H'; if (inA && !inH) return 'A';
    const tri = s => { s = norm(s).replace(/ /g, ''); const r = new Set(); for (let i = 0; i < s.length - 2; i++) r.add(s.slice(i, i + 3)); return r; };
    const t = tri(txt), sc = ns => Math.max(...ns.map(n => [...tri(n)].filter(x => t.has(x)).length));
    return sc(hs) >= sc(as) ? 'H' : 'A';
  }
  // Devuelve función (h,a) -> 1 gana, 0 pierde, 0.5 devuelve (push), o null si no se sabe valorar.
  function predicado(t, s, lab, H, A) {
    const hcp = /hcp=(-?[\d.]+)/.exec(s), tot = /total=([\d.]+)/.exec(s);
    const L = lab.replace(/\s+/g, ' ').trim();
    const ou = (x, line) => { const m = /^(Más|Menos) de ([\d,]+)$/.exec(x); if (!m) return null; const v = num(m[2]);
      return m[1] === 'Más' ? (g => g > v ? 1 : g === v ? 0.5 : 0) : (g => g < v ? 1 : g === v ? 0.5 : 0); };
    const res = x => { x = x.trim(); if (x === 'Empate' || x === 'empate') return (h, a) => h === a;
      return cual(x, H, A) === 'H' ? (h, a) => h > a : (h, a) => h < a; };
    const dc = x => { // "H o empate", "H o A", "H/empate", "H/A"
      const parts = x.split(/ o |\//).map(z => z.trim());
      const fs = parts.map(res); return (h, a) => fs.some(f => f(h, a)); };
    if (t === 'Resultado' && s.includes('prematch')) { const f = res(L); return { f: (h, a) => +f(h, a), gar: cual(L, H, A) === 'H' ? 'H' : 'A', draw: L === 'Empate' }; }
    if (t === 'Doble oportunidad') { const f = dc(L); return { f: (h, a) => +f(h, a) }; }
    if (t.startsWith('Ganador sin empate')) { const w = cual(L, H, A); return { f: (h, a) => h === a ? 0.5 : +((h > a) === (w === 'H')) }; }
    if (t === 'Número total de goles' && tot) { const g = ou(L); return g && { f: (h, a) => g(h + a) }; }
    if (/^Número total de goles marcados por /.test(t) && tot) { const w = cual(t.slice(34), H, A), g = ou(L);
      return g && { f: (h, a) => g(w === 'H' ? h : a) }; }
    if (t === 'Hándicap asiático (handicap)' && hcp) { const v = num(hcp[1]), w = cual(L, H, A);
      if (Math.abs(v * 2 - Math.round(v * 2)) > 1e-9) return null; // cuartos: no se valoran
      return { f: (h, a) => { const d = (w === 'H' ? h - a + v : a - h - v); return d > 0 ? 1 : d === 0 ? 0.5 : 0; } }; }
    let m = /^Hándicap\|(.+) gana por al menos (\d+) goles? de diferencia$/.exec(t);
    if (m) { const w = cual(m[1], H, A), n = +m[2], si = L === 'Sí';
      return { f: (h, a) => +(((w === 'H' ? h - a : a - h) >= n) === si) }; }
    m = /^(.+) mantiene su portería a cero$/.exec(t);
    if (m) { const w = cual(m[1], H, A), si = L === 'Sí'; return { f: (h, a) => +(((w === 'H' ? a : h) === 0) === si) }; }
    m = /^(.+) gana y mantiene la portería a cero$/.exec(t);
    if (m) { const w = cual(m[1], H, A), si = L === 'Sí';
      return { f: (h, a) => +((w === 'H' ? h > a && a === 0 : a > h && h === 0) === si) }; }
    if (t === 'Ambos equipos marcan') { const si = L === 'Sí'; return { f: (h, a) => +((h > 0 && a > 0) === si) }; }
    if (t === '¿Qué equipo marcará?') {
      if (L === 'Ninguno') return { f: (h, a) => +(h + a === 0) };
      if (L === 'Ambos equipos') return { f: (h, a) => +(h > 0 && a > 0) };
      const w = cual(L.replace('Solo ', ''), H, A); return { f: (h, a) => +(w === 'H' ? h > 0 && a === 0 : a > 0 && h === 0) }; }
    if ((t === 'Doble oportunidad y total' || t === 'Resultado y número total de goles') && tot) {
      m = /^(.+) y (más|menos) de ([\d,]+)$/.exec(L); if (!m) return null;
      const f = t.startsWith('Doble') ? dc(m[1]) : res(m[1]), v = num(m[3]), mas = m[2] === 'más';
      return { f: (h, a) => +(f(h, a) && (mas ? h + a > v : h + a < v)) }; }
    if (t === 'Doble oportunidad y ambos equipos marcan' || t === 'Resultado y ambos equipos marcan') {
      m = /^(.+) y (sí|no)$/.exec(L); if (!m) return null;
      const f = t.startsWith('Doble') ? dc(m[1]) : res(m[1]), si = m[2] === 'sí';
      return { f: (h, a) => +(f(h, a) && ((h > 0 && a > 0) === si)) }; }
    return null;
  }
  const errores = [], candidatas = [], ajustes = [];
  for (const [div, id, fecha, H, A] of window.__partidos) {
    const bets = window.__FULL[id] || [];
    const r = bets.find(b => b.t === 'Resultado' && b.s.includes('prematch'));
    if (!r || r.o.length !== 3) continue;
    CUR = { H: [H, r.o[0][0].trim()], A: [A, r.o[2][0].trim()] };
    const q = r.o.map(x => x[1]), inv = q.map(x => 1 / x), sm = inv.reduce((a, b) => a + b);
    const tb = bets.find(b => b.t === 'Número total de goles' && b.s === 'total=2.5');
    let to = null;
    if (tb) { const ov = tb.o.find(x => x[0].startsWith('Más')), un = tb.o.find(x => x[0].startsWith('Menos'));
      if (ov && un) to = (1 / ov[1]) / (1 / ov[1] + 1 / un[1]); }
    // r.o viene en orden local, empate, visitante
    const [l, mu] = ajustar(inv[0] / sm, inv[1] / sm, inv[2] / sm, to);
    const M = matriz(l, mu);
    ajustes.push([div, H, A, +l.toFixed(2), +mu.toFixed(2), +(100 * (sm - 1)).toFixed(1)]);
    for (const b of bets) for (const [lab, cuota] of b.o) {
      const pr = predicado(b.t, b.s, lab, H, A); if (!pr) continue;
      let pw = 0, pp = 0;
      for (let h = 0; h <= MAXG; h++) for (let a = 0; a <= MAXG; a++) {
        let v = pr.f(h, a);
        if (pr.gar && !pr.draw && v === 0) { const [pl, pv] = pLead(h, a); v = pr.gar === 'H' ? pl : pv; } // Garantía 2 goles
        pw += M[h][a] * (v === 0.5 ? 0 : v); pp += M[h][a] * (v === 0.5 ? 1 : 0); }
      const pl = 1 - pw - pp, ev = pw * (cuota - 1) - pl, justa = pw > 0 ? 1 + pl / pw : 999;
      const fila = { div, id, partido: `${H} - ${A}`, fecha, mercado: b.t + (b.s && !b.s.includes('prematch') ? ` [${b.s}]` : ''),
                     apuesta: lab.replace(/\s+/g, ' '), cuota, justa: +justa.toFixed(2), prob: +(100 * pw).toFixed(1),
                     push: +(100 * pp).toFixed(1), ev: +(100 * ev).toFixed(1) };
      if (ev > EV_ERROR && pw > 0.03 && b.t !== 'Resultado') errores.push(fila); // el 1X2 es la base del ajuste
      // Regla de sebas (4/12): cuota >= 1,20, se pierde solo lo apostado, ganancia > 2 puntos.
      if (cuota >= CUOTA_MIN && ev > EV_MIN && b.t !== 'Resultado') candidatas.push({ ...fila, kelly: +((pw * (cuota - 1) - pl) / (cuota - 1)).toFixed(3) });
    }
  }
  errores.sort((a, b) => b.ev - a.ev); candidatas.sort((a, b) => b.ev - a.ev);
  window.__ESC = { errores, candidatas, ajustes };
  return { n_errores: errores.length, n_candidatas: candidatas.length };
};

// Exporta las cuotas leídas (window.__partidos + window.__FULL) al formato de data/cuotas_winamax.csv
// (Partido,Mercado,Apuesta,Cuota) para que comparador_cuotas.py las compare con Pinnacle y el resto de casas.
// Uso: copy(window.__exportarCSV()) y pegar en data/cuotas_winamax.csv.
window.__exportarCSV = () => {
  const lineas = ['Partido,Mercado,Apuesta,Cuota'];
  const limpio = s => String(s).replace(/,/g, ' ').replace(/\s+/g, ' ').trim();
  for (const [, id, , H, A] of window.__partidos) {
    const bets = window.__FULL[id] || [], P = `${limpio(H)}-${limpio(A)}`;
    const add = (m, a, c) => lineas.push(`${P},${m},${a},${c}`);
    const r = bets.find(b => b.t === 'Resultado' && b.s.includes('prematch'));
    if (r && r.o.length === 3) { // orden local, empate, visitante
      add('1X2', `1 (${limpio(H)})`, r.o[0][1]); add('1X2', 'X (empate)', r.o[1][1]); add('1X2', `2 (${limpio(A)})`, r.o[2][1]);
    }
    for (const b of bets) {
      if (b.t === 'Número total de goles' && /total=/.test(b.s))
        for (const [lab, c] of b.o) { const m = /^(Más|Menos) de ([\d,]+)$/.exec(lab.trim()); if (m) add('Goles totales', `${m[1]} de ${m[2].replace(',', '.')}`, c); }
      if (b.t === 'Ambos equipos marcan') for (const [lab, c] of b.o) add('Ambos marcan', lab.trim(), c);
    }
  }
  return lineas.join('\n');
};
