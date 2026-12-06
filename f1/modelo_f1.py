"""Modelo de probabilidades de F1: victoria, podio, top 6, puntos, pole, abandono y duelos.

Cómo funciona
-------------
1. Para cada piloto y GP se calculan, SOLO con carreras anteriores, unas medias móviles
   exponenciales (forma en carrera, ritmo a una vuelta, ritmo del coche/equipo, podios,
   victorias, poles, fiabilidad) y su "especialidad" en ese circuito.
2. Un modelo de Plackett-Luce (logit ordenado, el estándar para carreras) aprende cuánto
   pesa cada variable para ordenar a los que terminan. Hay tres versiones:
     - "pre":  antes de la clasificación (mercados de ganador a largo plazo / del viernes)
     - "post": con la parrilla ya conocida (el sábado por la noche / domingo)
     - "pole": orden de la clasificación
3. Un modelo logístico estima la probabilidad de abandono de cada piloto.
4. Monte Carlo: se simulan 50.000 carreras (abandonos + orden de llegada) y se cuentan
   victorias, podios, top 6, top 10, duelos y número de abandonos.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import datos_f1 as D

# años de cambio grande de reglamento: el coche de un año dice poco del siguiente
REGLAMENTO = {2009, 2014, 2017, 2022, 2026}
A_FORMA, A_QUALI, A_EQUIPO, A_PODIO, A_DNF = 0.20, 0.20, 0.20, 0.15, 0.08

# 'f_quali' = forma a una vuelta (media móvil); 'quali' = posición real en clasificación
F_PRE = ["forma", "f_quali", "eq_quali", "eq_forma", "podio", "victoria", "circuito"]
F_POST = F_PRE + ["log_parrilla", "pole_parrilla"]
F_POLE = ["f_quali", "eq_quali", "forma", "pole", "circuito"]
F_DNF = ["dnf", "eq_dnf", "dnf_circuito", "salida_atras"]


def _ewma(viejo, nuevo, a):
    return nuevo if viejo is None else (1 - a) * viejo + a * nuevo


@dataclass
class Estado:
    """Estado de forma de pilotos y equipos tras la última carrera procesada."""
    pil: dict = field(default_factory=dict)
    eq: dict = field(default_factory=dict)
    circ: dict = field(default_factory=dict)   # (piloto, circuito) -> [suma_delta, n]
    dnf_circ: dict = field(default_factory=dict)  # circuito -> [abandonos, salidas]
    year: int = None
    dnf_global: float = 0.12

    def nueva_temporada(self, year):
        lam_p = 0.75
        lam_e = 0.35 if year in REGLAMENTO else 0.7
        for d in self.pil.values():
            for k in ("forma", "quali"):
                d[k] = 0.5 + lam_p * (d[k] - 0.5)
            for k in ("podio", "victoria", "pole"):
                d[k] *= lam_p
        for e in self.eq.values():
            for k in ("quali", "forma"):
                e[k] = 0.5 + lam_e * (e[k] - 0.5)
        self.year = year

    def features(self, driver, equipo, circuito, grid=None, n=20):
        e = self.eq.get(equipo) or {"quali": 0.35, "forma": 0.35, "dnf": self.dnf_global}
        d = self.pil.get(driver)
        if d is None:  # novato: hereda el coche y algo menos de nivel
            d = {"forma": e["forma"] - 0.05, "quali": e["quali"] - 0.05, "podio": 0.0,
                 "victoria": 0.0, "pole": 0.0, "dnf": self.dnf_global}
        c = self.circ.get((driver, circuito), [0.0, 0])
        dc = self.dnf_circ.get(circuito, [0, 0])
        f = {
            "forma": d["forma"], "f_quali": d["quali"], "eq_quali": e["quali"], "eq_forma": e["forma"],
            "podio": d["podio"], "victoria": d["victoria"], "pole": d["pole"],
            "circuito": c[0] / (c[1] + 2),
            "dnf": d["dnf"], "eq_dnf": e["dnf"],
            "dnf_circuito": (dc[0] + 10 * self.dnf_global) / (dc[1] + 10),
        }
        g = grid if grid is not None and grid == grid and grid >= 1 else n
        f["log_parrilla"] = np.log(g)
        f["pole_parrilla"] = float(g == 1)
        f["salida_atras"] = float(g > 10)
        return f

    def actualiza(self, carrera):
        """carrera: filas de pilotos() de un GP ya disputado."""
        n = len(carrera)
        fin = carrera.dropna(subset=["pos"])
        nfin = max(len(fin), 2)
        rank_fin = fin["pos"].rank(method="first")
        q = carrera["quali"].rank(method="first")
        circ = carrera["circuitId"].iloc[0]
        dc = self.dnf_circ.setdefault(circ, [0, 0])
        for idx, r in carrera.iterrows():
            drv, eq = r["driverId"], r["constructorId"]
            d = self.pil.setdefault(drv, {"forma": None, "quali": None, "podio": 0.0, "victoria": 0.0,
                                          "pole": 0.0, "dnf": None})
            qp = 1 - (q[idx] - 1) / max(n - 1, 1) if q[idx] == q[idx] else None
            if qp is not None:
                # especialidad de circuito: cuánto mejor clasifica aquí que su media del momento
                if d["quali"] is not None:
                    c = self.circ.setdefault((drv, circ), [0.0, 0])
                    c[0] += qp - d["quali"]
                    c[1] += 1
                d["quali"] = _ewma(d["quali"], qp, A_QUALI)
            if idx in rank_fin.index:
                fp = 1 - (rank_fin[idx] - 1) / (nfin - 1)
                d["forma"] = _ewma(d["forma"], fp, A_FORMA)
            elif d["forma"] is None:
                d["forma"] = 0.3
            if d["quali"] is None:
                d["quali"] = 0.3
            d["podio"] = _ewma(d["podio"], float(r["podio"]), A_PODIO)
            d["victoria"] = _ewma(d["victoria"], float(r["victoria"]), A_PODIO)
            d["pole"] = _ewma(d["pole"], float(r["pole"]), A_PODIO)
            d["dnf"] = _ewma(d["dnf"] if d["dnf"] is not None else self.dnf_global, float(r["dnf"]), A_DNF)
            dc[0] += r["dnf"]
            dc[1] += 1
        for eq, g in carrera.groupby("constructorId"):
            e = self.eq.setdefault(eq, {"quali": None, "forma": None, "dnf": self.dnf_global})
            qp = [1 - (q[i] - 1) / max(n - 1, 1) for i in g.index if q[i] == q[i]]
            if qp:
                e["quali"] = _ewma(e["quali"], float(np.mean(qp)), A_EQUIPO)
            fp = [1 - (rank_fin[i] - 1) / (nfin - 1) for i in g.index if i in rank_fin.index]
            e["forma"] = _ewma(e["forma"], float(np.mean(fp)) if fp else 0.2, A_EQUIPO)
            e["quali"] = 0.3 if e["quali"] is None else e["quali"]
            e["dnf"] = _ewma(e["dnf"], float(g["dnf"].mean()), A_DNF)
        self.dnf_global = 0.97 * self.dnf_global + 0.03 * carrera["dnf"].mean()


def construir_features(desde=2006):
    """Recorre todas las carreras en orden y guarda las features previas a cada GP."""
    p = D.pilotos()
    p = p[p.year >= desde]
    est = Estado()
    filas = []
    for rid, carrera in p.groupby("raceId", sort=False):
        y = int(carrera["year"].iloc[0])
        if est.year != y:
            est.nueva_temporada(y)
        circ = carrera["circuitId"].iloc[0]
        n = len(carrera)
        for _, r in carrera.iterrows():
            f = est.features(r["driverId"], r["constructorId"], circ, r["grid"], n)
            f.update({"raceId": rid, "year": y, "round": r["round"], "date": r["date"],
                      "grandPrixId": r["grandPrixId"], "circuitId": circ, "driverId": r["driverId"],
                      "constructorId": r["constructorId"], "pos": r["pos"], "quali": r["quali"],
                      "grid": r["grid"], "y_dnf": r["dnf"], "y_victoria": r["victoria"],
                      "y_podio": r["podio"], "y_top6": r["top6"], "y_top10": r["puntos_top10"],
                      "y_pole": r["pole"]})
            filas.append(f)
        est.actualiza(carrera)
    df = pd.DataFrame(filas)
    return df, est


# ---------------- Plackett-Luce ----------------
class PlackettLuce:
    def __init__(self, cols, k=3, l2=0.01):
        self.cols, self.k, self.l2 = cols, k, l2
        self.b = np.zeros(len(cols))
        self.mu = None
        self.sd = None

    def _X(self, df):
        X = df[self.cols].to_numpy(float)
        if self.mu is None:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return (X - self.mu) / self.sd

    def fit(self, df, orden_col, iters=30):
        self.mu = None
        X = self._X(df)
        grupos = []
        for _, idx in df.groupby("raceId").indices.items():
            o = df[orden_col].to_numpy()[idx]
            ok = ~np.isnan(o)
            if ok.sum() < 2:
                continue
            idx_ok = idx[ok]
            orden = idx_ok[np.argsort(o[ok], kind="stable")]
            grupos.append(orden)
        self.grupos_ = grupos
        b = np.zeros(len(self.cols))
        ll = self._ll(X, grupos, b)[0]
        for _ in range(iters):
            ll, g, H = self._ll(X, grupos, b)
            paso = np.linalg.solve(H, g)
            t = 1.0
            while t > 1e-4:  # Newton con búsqueda de paso
                nb = b - t * paso
                nll = self._ll(X, grupos, nb, solo_ll=True)
                if nll >= ll - 1e-9:
                    break
                t /= 2
            b = nb
            if np.abs(t * paso).max() < 1e-6:
                break
        self.b = b
        return self

    def _ll(self, X, grupos, b, solo_ll=False):
        ll = -0.5 * self.l2 * b @ b
        g = -self.l2 * b
        H = -self.l2 * np.eye(len(b))
        for orden in grupos:
            Xr = X[orden]
            u = Xr @ b
            for j in range(min(self.k, len(orden) - 1)):
                uu = u[j:] - u[j:].max()
                w = np.exp(uu)
                s = w.sum()
                ll += uu[0] - np.log(s)
                if solo_ll:
                    continue
                w /= s
                xm = w @ Xr[j:]
                g += Xr[j] - xm
                H -= (Xr[j:].T * w) @ Xr[j:] - np.outer(xm, xm)
        return ll if solo_ll else (ll, g, H)

    def utilidad(self, df):
        return self._X(df) @ self.b

    def coeficientes(self):
        return pd.Series(self.b, index=self.cols)


class Logistica:
    def __init__(self, cols, l2=0.01):
        self.cols, self.l2 = cols, l2

    def fit(self, df, y):
        X = df[self.cols].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        X = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        y = df[y].to_numpy(float)
        b = np.zeros(X.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-X @ b))
            g = X.T @ (y - p) - self.l2 * b
            H = -(X.T * (p * (1 - p))) @ X - self.l2 * np.eye(len(b))
            paso = np.linalg.solve(H, g)
            b -= paso
            if np.abs(paso).max() < 1e-8:
                break
        self.b = b
        return self

    def predict(self, df):
        X = (df[self.cols].to_numpy(float) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(self.b[0] + X @ self.b[1:])))


@dataclass
class ModeloF1:
    """En el backtest, entrenar solo con el ganador (k=1) da mejor ganador y con el top 3
    (k=3) mejor podio / top 6 / top 10, así que se usan los dos."""
    pre: PlackettLuce       # orden de llegada (k=3), sin parrilla
    post: PlackettLuce      # orden de llegada (k=3), con parrilla
    pre_win: PlackettLuce   # ganador (k=1), sin parrilla
    post_win: PlackettLuce  # ganador (k=1), con parrilla
    pole: PlackettLuce
    dnf: Logistica

    @classmethod
    def entrenar(cls, df, k=3):
        return cls(
            pre=PlackettLuce(F_PRE, k=k).fit(df, "pos"),
            post=PlackettLuce(F_POST, k=k).fit(df, "pos"),
            pre_win=PlackettLuce(F_PRE, k=1).fit(df, "pos"),
            post_win=PlackettLuce(F_POST, k=1).fit(df, "pos"),
            pole=PlackettLuce(F_POLE, k=3).fit(df, "quali"),
            dnf=Logistica(F_DNF).fit(df, "y_dnf"),
        )

    def predecir(self, carrera, con_parrilla, sims=50_000, semilla=0):
        """Probabilidades por piloto + la matriz de simulaciones (para duelos y abandonos)."""
        orden, gana = (self.post, self.post_win) if con_parrilla else (self.pre, self.pre_win)
        p_dnf = self.dnf.predict(carrera)
        sim = simular(orden.utilidad(carrera), p_dnf, sims, semilla)
        pr = probabilidades(sim)
        sim_w = simular(gana.utilidad(carrera), p_dnf, sims, semilla + 1)
        pr["victoria"] = (sim_w == 1).mean(0)
        pr["pole"] = prob_pole(self.pole.utilidad(carrera))
        pr.index = carrera.index
        return pr, sim


def simular(util, p_dnf, n_sims=50_000, semilla=0, util_pole=None):
    """Monte Carlo de una carrera. Devuelve matriz de posiciones (n_sims x pilotos), 0 = abandono."""
    rng = np.random.default_rng(semilla)
    n = len(util)
    dnf = rng.random((n_sims, n)) < p_dnf
    gum = util + rng.gumbel(size=(n_sims, n))
    gum[dnf] = -np.inf
    orden = np.argsort(-gum, axis=1)
    pos = np.empty_like(orden)
    rows = np.arange(n_sims)[:, None]
    pos[rows, orden] = np.arange(1, n + 1)
    pos[dnf] = 0
    return pos


def probabilidades(sim):
    fin = sim > 0
    return pd.DataFrame({
        "victoria": (sim == 1).mean(0),
        "podio": (fin & (sim <= 3)).mean(0),
        "top6": (fin & (sim <= 6)).mean(0),
        "top10": (fin & (sim <= 10)).mean(0),
        "termina": fin.mean(0),
    })


def prob_pole(util):
    w = np.exp(util - util.max())
    return w / w.sum()
