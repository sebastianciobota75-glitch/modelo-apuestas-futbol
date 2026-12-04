"""Modelos estadísticos clásicos de fútbol, con decaimiento temporal (los partidos
recientes pesan más). Son los métodos públicos más citados en trading deportivo:

- poisson:        Maher (1982). Goles de cada equipo ~ Poisson(ataque × defensa rival × campo).
- dixon_coles:    Dixon y Coles (1997). Poisson + corrección de marcadores bajos (0-0, 1-0, 0-1, 1-1)
                  + decaimiento temporal. Es la base de muchos modelos profesionales.
- poisson_biv:    Poisson bivariante (Karlis y Ntzoufras, 2003). Permite correlación entre los
                  goles de ambos equipos, lo que mejora la predicción de empates.
- bradley_terry:  Bradley-Terry con empates (Davidson, 1970). Solo usa quién gana, no los goles.

Cada modelo se reajusta cada REAJUSTE_DIAS usando solo partidos anteriores (sin trampas).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

XI = 0.0019            # decaimiento por día (vida media ≈ 1 año, como en Dixon-Coles)
VENTANA_DIAS = 3 * 365
REAJUSTE_DIAS = 14
RIDGE = 0.5            # regularización: equipos con pocos datos se acercan a la media
MAX_GOLES = 10
G = np.arange(MAX_GOLES + 1)


# ------------------------------------------------------------------ verosimilitudes
def _lambdas(theta, n, hi, ai):
    ata, dfn, casa = theta[:n], theta[n:2 * n], theta[2 * n]
    return np.exp(casa + ata[hi] + dfn[ai]), np.exp(ata[ai] + dfn[hi])


def _nll_poisson(theta, n, hi, ai, x, y, w):
    lam, mu = _lambdas(theta, n, hi, ai)
    ll = x * np.log(lam) - lam + y * np.log(mu) - mu
    return -(w * ll).sum() + RIDGE * (theta[:2 * n] ** 2).sum()


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return np.clip(t, 1e-6, None)


def _nll_dc(theta, n, hi, ai, x, y, w):
    lam, mu = _lambdas(theta, n, hi, ai)
    rho = np.tanh(theta[2 * n + 1]) * 0.3
    ll = x * np.log(lam) - lam + y * np.log(mu) - mu + np.log(_tau(x, y, lam, mu, rho))
    return -(w * ll).sum() + RIDGE * (theta[:2 * n] ** 2).sum()


def _bp_logpmf(x, y, l1, l2, l3):
    m = np.minimum(x, y)
    s = np.zeros_like(l1)
    for k in range(int(m.max()) + 1 if len(m) else 1):
        term = np.exp(gammaln(x + 1) - gammaln(np.maximum(x - k, 0) + 1) - gammaln(k + 1) - gammaln(np.maximum(y - k, 0) + 1)
                      + gammaln(y + 1) - gammaln(k + 1) + gammaln(k + 1)
                      + k * np.log(l3 / (l1 * l2)))
        s += np.where(k <= m, term, 0)
    return -(l1 + l2 + l3) + x * np.log(l1) - gammaln(x + 1) + y * np.log(l2) - gammaln(y + 1) + np.log(s)


def _nll_bp(theta, n, hi, ai, x, y, w):
    l1, l2 = _lambdas(theta, n, hi, ai)
    l3 = np.exp(theta[2 * n + 1]) * np.ones_like(l1)
    return -(w * _bp_logpmf(x, y, l1, l2, l3)).sum() + RIDGE * (theta[:2 * n] ** 2).sum()


def _bt_probs(theta, n, hi, ai):
    s, casa, nu = theta[:n], theta[n], np.exp(theta[n + 1])
    ph, pa = np.exp(s[hi] + casa), np.exp(s[ai])
    pd_ = nu * np.sqrt(ph * pa)
    tot = ph + pa + pd_
    return np.stack([ph / tot, pd_ / tot, pa / tot], axis=1)


def _nll_bt(theta, n, hi, ai, x, y, w):
    p = _bt_probs(theta, n, hi, ai)
    res = np.where(x > y, 0, np.where(x == y, 1, 2))
    return -(w * np.log(p[np.arange(len(res)), res])).sum() + RIDGE * (theta[:n] ** 2).sum()


MODELOS = {  # nombre: (función de coste, nº parámetros extra, valores iniciales extra)
    "poisson": (_nll_poisson, 1, [0.25]),
    "dixon_coles": (_nll_dc, 2, [0.25, -0.3]),
    "poisson_biv": (_nll_bp, 2, [0.25, -2.5]),
    "bradley_terry": (_nll_bt, 2, [0.3, -0.3]),
}


# ------------------------------------------------------------------ predicción 1X2
def _prob_1x2(nombre, theta, n, hi, ai):
    if nombre == "bradley_terry":
        return _bt_probs(theta, n, hi, ai)
    lam, mu = _lambdas(theta, n, hi, ai)
    X, Y = G[None, :, None], G[None, None, :]
    if nombre == "poisson_biv":
        l3 = np.exp(theta[2 * n + 1])
        xs, ys = np.meshgrid(G, G, indexing="ij")
        mat = np.exp(np.stack([_bp_logpmf(xs.ravel().astype(float), ys.ravel().astype(float),
                                          np.full(xs.size, a), np.full(xs.size, b), np.full(xs.size, l3))
                               .reshape(xs.shape) for a, b in zip(lam, mu)]))
    else:
        px = np.exp(X * np.log(lam[:, None, None]) - lam[:, None, None] - gammaln(X + 1))
        py = np.exp(Y * np.log(mu[:, None, None]) - mu[:, None, None] - gammaln(Y + 1))
        mat = px * py
        if nombre == "dixon_coles":
            rho = np.tanh(theta[2 * n + 1]) * 0.3
            mat[:, 0, 0] *= 1 - lam * mu * rho
            mat[:, 0, 1] *= 1 + lam * rho
            mat[:, 1, 0] *= 1 + mu * rho
            mat[:, 1, 1] *= 1 - rho
    mat = mat / mat.sum(axis=(1, 2), keepdims=True)
    return np.stack([np.tril(mat, -1).sum(axis=(1, 2)), np.trace(mat, axis1=1, axis2=2),
                     np.triu(mat, 1).sum(axis=(1, 2))], axis=1)


def _ajustar(nombre, train, equipos, theta0, hoy):
    fn, extra, ini = MODELOS[nombre]
    n = len(equipos)
    idx = {e: i for i, e in enumerate(equipos)}
    hi = train["HomeTeam"].map(idx).to_numpy()
    ai = train["AwayTeam"].map(idx).to_numpy()
    x, y = train["FTHG"].to_numpy(float), train["FTAG"].to_numpy(float)
    w = np.exp(-XI * (hoy - train["Date"]).dt.days.to_numpy())
    if theta0 is None:
        theta0 = np.concatenate([np.zeros(n if nombre == "bradley_terry" else 2 * n), ini])
    r = minimize(fn, theta0, args=(n, hi, ai, x, y, w), method="L-BFGS-B", options={"maxiter": 300})
    return r.x


def predecir_liga(df_liga, nombres=tuple(MODELOS), desde=None):
    """Devuelve un DataFrame (índice = df_liga) con P(H), P(D), P(A) de cada modelo.
    Solo predice partidos a partir de `desde`; los anteriores quedan en NaN."""
    df_liga = df_liga.sort_values("Date")
    equipos = sorted(set(df_liga["HomeTeam"]) | set(df_liga["AwayTeam"]))
    idx = {e: i for i, e in enumerate(equipos)}
    jugados = df_liga.dropna(subset=["FTHG", "FTAG"])
    out = pd.DataFrame(index=df_liga.index)
    inicio = max(pd.Timestamp(desde) if desde else df_liga["Date"].min(),
                 df_liga["Date"].min() + pd.Timedelta(days=300))
    thetas = {m: None for m in nombres}
    corte = inicio
    while corte <= df_liga["Date"].max():
        fin = corte + pd.Timedelta(days=REAJUSTE_DIAS)
        bloque = df_liga[(df_liga["Date"] >= corte) & (df_liga["Date"] < fin)]
        if len(bloque):
            train = jugados[(jugados["Date"] < corte) & (jugados["Date"] >= corte - pd.Timedelta(days=VENTANA_DIAS))]
            hi = bloque["HomeTeam"].map(idx).to_numpy()
            ai = bloque["AwayTeam"].map(idx).to_numpy()
            for m in nombres:
                thetas[m] = _ajustar(m, train, equipos, thetas[m], corte)
                p = _prob_1x2(m, thetas[m], len(equipos), hi, ai)
                out.loc[bloque.index, [f"{m}_H", f"{m}_D", f"{m}_A"]] = p
        corte = fin
    return out


def _tarea(args):
    g, m, desde = args
    return predecir_liga(g, (m,), desde)


def predecir_todo(df, nombres=tuple(MODELOS), desde=None):
    """Ajusta cada liga y modelo en paralelo (usa todos los núcleos del ordenador)."""
    from concurrent.futures import ProcessPoolExecutor
    tareas = [(g, m, desde) for m in nombres for _, g in df.groupby("Div")]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_tarea, tareas))
    por_modelo = [pd.concat([r for (_, mm, _), r in zip(tareas, res) if mm == m]) for m in nombres]
    return pd.concat(por_modelo, axis=1).reindex(df.index)
