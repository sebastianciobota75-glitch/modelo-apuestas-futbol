"""Simulación Montecarlo de partidos y cálculo de los mercados de apuestas más comunes.

1. Se obtienen los goles esperados de cada equipo (lambda local, mu visitante):
   - de Dixon-Coles ajustado con los partidos de la liga, y
   - se recalibran para que el 1X2 coincida con el mejor modelo (ensamble), manteniendo
     el total de goles que da Dixon-Coles.
2. Se ajustan por bajas (bajas.py).
3. Se simulan N marcadores (por defecto 200.000) con la distribución de Dixon-Coles
   y se cuenta en cuántos se cumple cada apuesta.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

MAXG = 10


GARANTIA = "1X2 + Garantía 2 goles"


def matriz_dc(lam, mu, rho=-0.08):
    g = np.arange(MAXG + 1)
    m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    m[0, 0] *= 1 - lam * mu * rho
    m[0, 1] *= 1 + lam * rho
    m[1, 0] *= 1 + mu * rho
    m[1, 1] *= 1 - rho
    return m / m.sum()


def _1x2(m):
    return np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()


def lambdas_desde_1x2(p_local, p_visit, total, rho=-0.08):
    """Busca (lam, mu) cuyo 1X2 se parezca al objetivo, penalizando apartarse del total de goles."""
    def coste(x):
        lam, mu = np.exp(x)
        h, _, a = _1x2(matriz_dc(lam, mu, rho))
        return (h - p_local) ** 2 + (a - p_visit) ** 2 + 0.002 * (lam + mu - total) ** 2
    r = minimize(coste, np.log([max(total * 0.6, 0.2), max(total * 0.4, 0.2)]), method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 2000})
    return tuple(np.exp(r.x))


def simular(lam, mu, rho=-0.08, n=200_000, semilla=0):
    m = matriz_dc(lam, mu, rho)
    rng = np.random.default_rng(semilla)
    idx = rng.choice(m.size, size=n, p=m.ravel())
    return idx // (MAXG + 1), idx % (MAXG + 1)


def ventajas(gl, gv, semilla=1):
    """Máxima ventaja que llega a tener cada equipo durante el partido.
    Con dos procesos de Poisson independientes, dado el marcador final el orden de los goles es
    un barajado al azar; se sortea uno por simulación. Ignora que el que gana suele relajarse,
    así que sobreestima un poco las remontadas tras ir 2 goles arriba."""
    rng = np.random.default_rng(semilla)
    max_l = np.maximum(gl - gv, 0).astype(int)
    max_v = np.maximum(gv - gl, 0).astype(int)
    claves = gl * 100 + gv
    for k in np.unique(claves):
        h, a = divmod(int(k), 100)
        if h == 0 or a == 0:
            continue
        idx = np.flatnonzero(claves == k)
        orden = np.tile(np.r_[np.ones(h, int), -np.ones(a, int)], (len(idx), 1))
        c = np.cumsum(rng.permuted(orden, axis=1), axis=1)
        max_l[idx] = np.maximum(c.max(1), 0)
        max_v[idx] = np.maximum(-c.min(1), 0)
    return max_l, max_v


def mercados(gl, gv, local="Local", visit="Visitante", vmax=None):
    """Probabilidad simulada de cada apuesta habitual.
    Devuelve lista de (mercado, apuesta, P(gana), P(devuelve), P(pierde media apuesta))."""
    d, t = gl - gv, gl + gv
    out = []
    def add(mer, ap, gana, push=None):
        push = np.zeros_like(gana) if push is None else push
        out.append((mer, ap, gana.mean(), push.mean(), 0.0))
    add("1X2", f"1 ({local})", d > 0)
    add("1X2", "X (empate)", d == 0)
    add("1X2", f"2 ({visit})", d < 0)
    if vmax is not None:
        # Garantía 2 Goles de Winamax: la apuesta "Resultado" prepartido se paga si el equipo
        # llega a ir 2 goles arriba, aunque luego no gane (no cuenta la prórroga).
        add(GARANTIA, f"1 ({local})", (d > 0) | (vmax[0] >= 2))
        add(GARANTIA, f"2 ({visit})", (d < 0) | (vmax[1] >= 2))
    add("Doble oportunidad", "1X", d >= 0)
    add("Doble oportunidad", "12", d != 0)
    add("Doble oportunidad", "X2", d <= 0)
    add("Empate no apuesta", local, d > 0, d == 0)
    add("Empate no apuesta", visit, d < 0, d == 0)
    for L in (0.5, 1.5, 2.5, 3.5, 4.5):
        add("Goles totales", f"Más de {L}", t > L)
        add("Goles totales", f"Menos de {L}", t < L)
    add("Ambos marcan", "Sí", (gl > 0) & (gv > 0))
    add("Ambos marcan", "No", (gl == 0) | (gv == 0))
    for L in (0.5, 1.5, 2.5):
        add(f"Goles {local}", f"Más de {L}", gl > L)
        add(f"Goles {visit}", f"Más de {L}", gv > L)
    add("Portería a cero", f"{local} no encaja", gv == 0)
    add("Portería a cero", f"{visit} no encaja", gl == 0)
    add("Gana sin encajar", local, (d > 0) & (gv == 0))
    add("Gana sin encajar", visit, (d < 0) & (gl == 0))
    for h in (-0.5, -1.5, -2.5, -3.5, +0.5, +1.5, +2.5):  # hándicap asiático del visitante
        add("Hándicap asiático", f"{visit} {h:+}", -d + h > 0)
    add("Margen de victoria", f"{visit} por 1", d == -1)
    add("Margen de victoria", f"{visit} por 2", d == -2)
    add("Margen de victoria", f"{visit} por 3+", d <= -3)
    for h in (-1, -2, -3):  # hándicap europeo (3 vías) para el local
        add("Hándicap europeo", f"{local} {h}", d + h > 0)
        add("Hándicap europeo", f"Empate hándicap {h}", d + h == 0)
    for h in (-0.5, -1.5, -2.5, -3.5, +0.5, +1.5, +2.5):  # hándicap asiático del local
        add("Hándicap asiático", f"{local} {h:+}", d + h > 0)
    add("Hándicap asiático", f"{local} -1", d > 1, d == 1)
    add("Hándicap asiático", f"{local} -2", d > 2, d == 2)
    # -2.25 = mitad a -2 y mitad a -2.5: si gana por 2 exactos, pierde media apuesta
    out.append(("Hándicap asiático", f"{local} -2.25", (d > 2).mean(), 0.0, (d == 2).mean()))
    add("Margen de victoria", f"{local} por 1", d == 1)
    add("Margen de victoria", f"{local} por 2", d == 2)
    add("Margen de victoria", f"{local} por 3+", d >= 3)
    for a, b in ((0, 1), (2, 3), (4, 6)):
        add("Rango de goles", f"{a}-{b} goles", (t >= a) & (t <= b))
    add("Rango de goles", "7+ goles", t >= 7)
    return out


def marcadores_top(gl, gv, k=8):
    vals, cnt = np.unique(np.stack([gl, gv], 1), axis=0, return_counts=True)
    orden = np.argsort(-cnt)[:k]
    return [(f"{vals[i][0]}-{vals[i][1]}", cnt[i] / len(gl)) for i in orden]


def valor_esperado(p_gana, p_push, p_media, cuota):
    """Beneficio esperado por unidad apostada."""
    p_pierde = 1 - p_gana - p_push - p_media
    return p_gana * (cuota - 1) - p_pierde - 0.5 * p_media


def cuota_justa(p_gana, p_push=0.0, p_media=0.0):
    """Cuota a partir de la cual la apuesta tiene valor esperado positivo."""
    p_pierde = 1 - p_gana - p_push - p_media
    return 1 + (p_pierde + 0.5 * p_media) / p_gana if p_gana > 0 else float("inf")


def mercados_winamax(m, local, visit):
    """Probabilidad exacta de cada selección, con los nombres de los mercados de Winamax.
    m: matriz de marcadores (filas = goles local, columnas = goles visitante).
    Abanico ampliado: diferencia de goles de 1 a 5 para los dos equipos, totales de 0,5 a 6,5,
    goles de cada equipo, ambos marcan, doble oportunidad, combinados resultado + goles."""
    g = np.arange(m.shape[0])
    d = g[:, None] - g[None, :]
    t = g[:, None] + g[None, :]
    gl = np.repeat(g[:, None], m.shape[1], 1)
    gv = np.repeat(g[None, :], m.shape[0], 0)
    P = lambda mask: float(m[mask].sum())
    out = []
    def add(mercado, sel, p):
        out.append((mercado, sel, p))
    add("Resultado", local, P(d > 0)); add("Resultado", "Empate", P(d == 0)); add("Resultado", visit, P(d < 0))
    add("Doble oportunidad", f"{local} o empate", P(d >= 0))
    add("Doble oportunidad", f"{visit} o empate", P(d <= 0))
    add("Doble oportunidad", f"{local} o {visit}", P(d != 0))
    for n in (2, 3, 4, 5):
        for eq, mask in ((local, d >= n), (visit, d <= -n)):
            p = P(mask)
            add(f"{eq} gana por al menos {n} goles de diferencia", "Sí", p)
            add(f"{eq} gana por al menos {n} goles de diferencia", "No", 1 - p)
    for L in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
        p = P(t > L)
        add("Total de goles", f"Más de {L:.1f}".replace(".", ","), p)
        add("Total de goles", f"Menos de {L:.1f}".replace(".", ","), 1 - p)
    for eq, gg in ((local, gl), (visit, gv)):
        for L in (0.5, 1.5, 2.5, 3.5):
            p = P(gg > L)
            add(f"Goles de {eq}", f"Más de {L:.1f}".replace(".", ","), p)
            add(f"Goles de {eq}", f"Menos de {L:.1f}".replace(".", ","), 1 - p)
    add("Ambos equipos marcan", "Sí", P((gl > 0) & (gv > 0)))
    add("Ambos equipos marcan", "No", 1 - P((gl > 0) & (gv > 0)))
    for L in (1.5, 2.5, 3.5, 4.5):
        lt = f"{L:.1f}".replace(".", ",")
        add("Resultado y total de goles", f"{local} o empate y menos de {lt}", P((d >= 0) & (t < L)))
        add("Resultado y total de goles", f"{local} y más de {lt}", P((d > 0) & (t > L)))
        add("Resultado y total de goles", f"{visit} o empate y menos de {lt}", P((d <= 0) & (t < L)))
    for L in (0.5, 1.5):
        lt = f"{L:.1f}".replace(".", ",")
        add("Doble oportunidad y total de goles", f"{local} o empate y más de {lt}", P((d >= 0) & (t > L)))
    return out
