"""Modelo de tarjetas y córners con árbitro, rivalidad y medias de equipo.

Mejora a `estadisticas.py` (que solo usa la media de cada equipo) añadiendo:
  - Árbitro: tarjetas por partido frente a la media de la liga (encogido hacia 1 según los
    partidos que lleve) y su historial con los dos equipos. Solo la Premier (E0) trae la
    columna Referee en football-data; en las demás ligas se puede pasar a mano al predecir.
  - Rivalidad: derbis y clásicos (lista fija) y las tarjetas/córners de los enfrentamientos
    directos anteriores frente a lo esperado.
  - Equipos: media exponencial de tarjetas propias, provocadas al rival, faltas, córners a
    favor y en contra.
  - Mercado 1X2: un partido igualado tiene más tarjetas; un favorito claro saca más córners.

Todo se calcula solo con partidos anteriores. El modelo es una regresión de Poisson sobre
el logaritmo de esas variables y la probabilidad de cada línea sale de una binomial negativa.

Backtest walk-forward (cada temporada se predice con un modelo entrenado solo con las
anteriores) contra dos referencias: la media de la liga y el modelo de equipos de
`estadisticas.py`. football-data no trae cuotas de tarjetas ni de córners, así que no se
puede medir el ROI contra la línea real: se mide el acierto de las selecciones de >= 80 %
y la cuota mínima a la que habrían sido rentables.

Uso:
  python tarjetas_corners.py backtest
  python tarjetas_corners.py predecir partidos.csv
      columnas: Div,Local,Visitante y, opcionales, Arbitro, Arbitro_media (tarjetas/partido
      esta temporada), Arbitro_partidos, CuotaL,CuotaX,CuotaV,CuotaMas25
"""
import glob
import os
import sys
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import nbinom
from sklearn.linear_model import PoissonRegressor

from features import RAIZ, leer_csv, parsear_fecha, unificar_nombres

ALFA_EQ = 0.06        # peso de cada partido nuevo en la media de un equipo
ALFA_LIGA = 0.02      # peso en la media de la liga (≈ 5 jornadas; ajustado en 2018/19-2020/21, antes del test)
M_ARBITRO = 12        # partidos "virtuales" de árbitro medio para encoger (1 = media de liga)
M_ARB_EQ = 6          # ídem para el historial del árbitro con un equipo
M_H2H = 4             # ídem para los enfrentamientos directos
DESDE = "2021"        # primera temporada del backtest (2021/22)
UMBRAL = 0.80
LIGAS = {"SP1": "LaLiga", "E0": "Premier League", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}

# --------------------------------------------------------------------------------------
# Derbis y clásicos. Se comparan con nombres normalizados (minúsculas, sin acentos) y con
# las variantes que usa football-data según la temporada.
# --------------------------------------------------------------------------------------
_DERBIS = {
    "SP1": [("Real Madrid", "Barcelona"), ("Real Madrid", "Ath Madrid"), ("Ath Madrid", "Barcelona"),
            ("Betis", "Sevilla"), ("Ath Bilbao", "Sociedad"), ("Barcelona", "Espanol"),
            ("Valencia", "Villarreal"), ("Valencia", "Levante"), ("Real Madrid", "Getafe"),
            ("Ath Madrid", "Getafe"), ("Real Madrid", "Vallecano"), ("Ath Madrid", "Vallecano"),
            ("Celta", "La Coruna"), ("Sp Gijon", "Oviedo"), ("Granada", "Malaga"),
            ("Ath Bilbao", "Osasuna"), ("Alaves", "Ath Bilbao"), ("Alaves", "Sociedad"),
            ("Real Madrid", "Leganes"), ("Ath Madrid", "Leganes"), ("Getafe", "Leganes")],
    "E0": [("Arsenal", "Tottenham"), ("Liverpool", "Everton"), ("Man United", "Man City"),
           ("Man United", "Liverpool"), ("Chelsea", "Tottenham"), ("Arsenal", "Chelsea"),
           ("West Ham", "Tottenham"), ("West Ham", "Chelsea"), ("Crystal Palace", "Brighton"),
           ("Newcastle", "Sunderland"), ("Aston Villa", "Birmingham"), ("Wolves", "West Brom"),
           ("Aston Villa", "West Brom"), ("Southampton", "Bournemouth"), ("Leeds", "Man United"),
           ("Nott'm Forest", "Leicester"), ("Arsenal", "Man United"), ("Fulham", "Chelsea"),
           ("Brentford", "Fulham"), ("Burnley", "Blackburn")],
    "D1": [("Dortmund", "Schalke 04"), ("Bayern Munich", "Dortmund"), ("FC Koln", "M'gladbach"),
           ("FC Koln", "Leverkusen"), ("Leverkusen", "M'gladbach"), ("Hamburg", "Werder Bremen"),
           ("Hamburg", "St Pauli"), ("Union Berlin", "Hertha"), ("Ein Frankfurt", "Mainz"),
           ("Stuttgart", "Freiburg"), ("Bayern Munich", "Augsburg"), ("Bayern Munich", "Nurnberg"),
           ("Hannover", "Werder Bremen"), ("Schalke 04", "Bochum"), ("Dortmund", "Bochum"),
           ("FC Koln", "Fortuna Dusseldorf"), ("Hoffenheim", "Stuttgart")],
    "I1": [("Inter", "Milan"), ("Roma", "Lazio"), ("Juventus", "Torino"), ("Genoa", "Sampdoria"),
           ("Inter", "Juventus"), ("Milan", "Juventus"), ("Napoli", "Roma"), ("Napoli", "Juventus"),
           ("Fiorentina", "Juventus"), ("Atalanta", "Brescia"), ("Verona", "Chievo"),
           ("Napoli", "Salernitana"), ("Fiorentina", "Empoli"), ("Bologna", "Fiorentina"),
           ("Atalanta", "Inter"), ("Atalanta", "Milan"), ("Lazio", "Napoli")],
    "F1": [("Paris SG", "Marseille"), ("Lyon", "St Etienne"), ("Marseille", "Lyon"),
           ("Nice", "Monaco"), ("Nice", "Marseille"), ("Lille", "Lens"), ("Rennes", "Nantes"),
           ("Bordeaux", "Nantes"), ("Paris SG", "Lyon"), ("Paris SG", "Paris FC"),
           ("Brest", "Lorient"), ("Brest", "Rennes"), ("Lorient", "Rennes"), ("Guingamp", "Rennes"),
           ("Metz", "Nancy"), ("Strasbourg", "Metz"), ("Montpellier", "Nimes"), ("Toulouse", "Bordeaux"),
           ("Ajaccio", "Bastia")],
}
_VARIANTES = {
    "ath madrid": ["atletico madrid"], "ath bilbao": ["athletic club", "athletic bilbao"],
    "sociedad": ["real sociedad"], "betis": ["real betis"], "espanol": ["espanyol"],
    "celta": ["celta vigo"], "vallecano": ["rayo vallecano"], "alaves": [],
    "man united": ["manchester utd", "manchester united"], "man city": ["manchester city"],
    "tottenham": ["tottenham hotspur"], "newcastle": ["newcastle united"], "west ham": ["west ham united"],
    "leeds": ["leeds united"], "nott'm forest": ["nottingham forest"], "wolves": ["wolverhampton"],
    "fc koln": ["koln", "1. fc koln"], "m'gladbach": ["gladbach", "monchengladbach"],
    "ein frankfurt": ["eintracht frankfurt"], "mainz": ["mainz 05"], "hamburg": ["hamburger sv"],
    "bayern munich": ["bayern munchen", "bayern"], "verona": ["hellas verona"],
    "paris sg": ["paris saint-germain", "psg"], "st etienne": ["saint-etienne"],
}


def norm(nombre):
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode().lower().strip()
    for base, vs in _VARIANTES.items():
        if s in vs:
            return base
    return s


DERBIS = {(d, frozenset((norm(a), norm(b)))) for d, pares in _DERBIS.items() for a, b in pares}


def es_derbi(div, a, b):
    return (div, frozenset((norm(a), norm(b)))) in DERBIS


# --------------------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------------------
_CUOTAS = {"H": ["AvgH", "BbAvH", "B365H", "PSH"], "D": ["AvgD", "BbAvD", "B365D", "PSD"],
           "A": ["AvgA", "BbAvA", "B365A", "PSA"], "O": ["Avg>2.5", "BbAv>2.5", "B365>2.5", "P>2.5"],
           "U": ["Avg<2.5", "BbAv<2.5", "B365<2.5", "P<2.5"]}


def _primera(d, cols):
    out = pd.Series(np.nan, index=d.index)
    for c in cols:
        if c in d.columns:
            out = out.fillna(pd.to_numeric(d[c], errors="coerce"))
    return out


def cargar():
    partes = []
    rutas = sorted(glob.glob(os.path.join(RAIZ, "data", "raw", "*_*.csv")))
    rutas += sorted(glob.glob(os.path.join(RAIZ, "data", "stats", "*_*.csv")))
    for ruta in rutas:
        liga, temp = os.path.basename(ruta)[:-4].split("_")
        d = leer_csv(ruta)
        if not {"HC", "HY"} <= set(d.columns):
            continue
        x = pd.DataFrame({"Div": liga, "Season": temp, "Date": d["Date"], "HomeTeam": d["HomeTeam"],
                          "AwayTeam": d["AwayTeam"]})
        x["Referee"] = d["Referee"] if "Referee" in d.columns else np.nan
        for c in ["HS", "AS", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]:
            x[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
        for k, cols in _CUOTAS.items():
            x["c" + k] = _primera(d, cols)
        x["fuente"] = 0 if "/raw/" in ruta.replace(os.sep, "/") else 1
        partes.append(x)
    df = pd.concat(partes, ignore_index=True)
    df["Date"] = parsear_fecha(df["Date"].astype(str))
    df = unificar_nombres(df.dropna(subset=["Date", "HomeTeam", "HC", "HY"]))
    # raw y stats de la temporada actual se solapan: el de stats (más reciente) manda,
    # pero las cuotas solo están en raw, así que se completan desde ahí.
    df = df.sort_values(["fuente"])
    claves = ["Div", "Date", "HomeTeam", "AwayTeam"]
    cuotas = df.groupby(claves)[["cH", "cD", "cA", "cO", "cU"]].first()
    df = df.drop_duplicates(claves, keep="last").drop(columns=["cH", "cD", "cA", "cO", "cU"])
    df = df.merge(cuotas, left_on=claves, right_index=True, how="left")
    df["Referee"] = df["Referee"].astype(str).str.strip().replace({"nan": np.nan, "": np.nan, "None": np.nan})
    df["TH"] = df["HY"] + df["HR"].fillna(0)
    df["TA"] = df["AY"] + df["AR"].fillna(0)
    return df.sort_values(["Date", "Div", "HomeTeam"]).reset_index(drop=True)


def _norm_arbitro(r):
    if not isinstance(r, str):
        return None
    # football-data escribe "A Taylor": el nombre de pila se reduce a la inicial
    s = norm(r).replace(".", " ").split()
    if len(s) > 1 and len(s[0]) > 1:
        s = [s[0][0]] + s[1:]
    return " ".join(s) if s else None


# --------------------------------------------------------------------------------------
# Variables previas al partido
# --------------------------------------------------------------------------------------
EQ_STATS = {"cards": ("TH", "TA"), "corners": ("HC", "AC"), "fouls": ("HF", "AF"), "shots": ("HS", "AS")}


class Estado:
    """Lleva las medias de equipos, ligas, árbitros y enfrentamientos directos."""

    def __init__(self):
        self.eq, self.liga, self.arb, self.arb_eq, self.h2h, self.n_eq = {}, {}, {}, {}, {}, {}

    def liga_media(self, div, st):
        return self.liga.get((div, st), {"cards": (2.2, 2.0), "corners": (5.4, 4.5), "fouls": (12, 12.5), "shots": (13.5, 11)}[st])

    def team(self, div, eq, st):
        lm = self.liga_media(div, st)
        m = (lm[0] + lm[1]) / 2
        return self.eq.get((div, eq, st), (m, m))

    def variables(self, r):
        v = {}
        div, h, a = r.Div, r.HomeTeam, r.AwayTeam
        for st in EQ_STATS:
            lm = self.liga_media(div, st)
            m = (lm[0] + lm[1]) / 2
            fh, ch = self.team(div, h, st)
            fa, ca = self.team(div, a, st)
            v[f"lg_{st}"] = lm[0] + lm[1]
            v[f"{st}_hf"] = np.log(fh / m)
            v[f"{st}_hc"] = np.log(ch / m)
            v[f"{st}_af"] = np.log(fa / m)
            v[f"{st}_ac"] = np.log(ca / m)
        v["nuevo_h"] = float(self.n_eq.get((div, h), 0) < 5)
        v["nuevo_a"] = float(self.n_eq.get((div, a), 0) < 5)
        # árbitro (factor multiplicativo sobre la media de tarjetas de la liga)
        ref = _norm_arbitro(getattr(r, "Referee", None))
        s, n = self.arb.get((div, ref), (0.0, 0)) if ref else (0.0, 0)
        v["arb_n"] = n
        v["arb_fac"] = (s + M_ARBITRO) / (n + M_ARBITRO) if ref else 1.0
        sh, nh = self.arb_eq.get((div, ref, h), (0.0, 0)) if ref else (0.0, 0)
        sa, na = self.arb_eq.get((div, ref, a), (0.0, 0)) if ref else (0.0, 0)
        v["arb_eq_n"] = nh + na
        v["arb_eq_fac"] = (sh + sa + M_ARB_EQ * v["arb_fac"]) / (nh + na + M_ARB_EQ) / v["arb_fac"] if ref else 1.0
        v["con_arb"] = float(ref is not None)
        # rivalidad
        par = (div, frozenset((h, a)))
        hc, hcn, hk, _ = self.h2h.get(par, (0.0, 0.0, 0, None))
        v["h2h_n"] = hk
        v["h2h_cards"] = (hc + M_H2H) / (hk + M_H2H)
        v["h2h_corners"] = (hcn + M_H2H) / (hk + M_H2H)
        v["derbi"] = float(es_derbi(div, h, a))
        # mercado
        cH, cD, cA = getattr(r, "cH", np.nan), getattr(r, "cD", np.nan), getattr(r, "cA", np.nan)
        if np.all(np.isfinite([cH, cD, cA])) and min(cH, cD, cA) > 1:
            ih, idr, ia = 1 / cH, 1 / cD, 1 / cA
            s_ = ih + idr + ia
            v["p_h"], v["p_a"] = ih / s_, ia / s_
        else:
            v["p_h"], v["p_a"] = np.nan, np.nan
        cO, cU = getattr(r, "cO", np.nan), getattr(r, "cU", np.nan)
        v["p_o25"] = (1 / cO) / (1 / cO + 1 / cU) if np.isfinite(cO) and np.isfinite(cU) and cO > 1 else np.nan
        return v

    def actualizar(self, r, esperado_cards, esperado_corners):
        div, h, a = r.Div, r.HomeTeam, r.AwayTeam
        for st, (ch, ca) in EQ_STATS.items():
            xh, xa = getattr(r, ch), getattr(r, ca)
            if pd.isna(xh) or pd.isna(xa):
                continue
            for eq, f, c in ((h, xh, xa), (a, xa, xh)):
                e = self.team(div, eq, st)
                self.eq[(div, eq, st)] = (e[0] + ALFA_EQ * (f - e[0]), e[1] + ALFA_EQ * (c - e[1]))
            lm = self.liga_media(div, st)
            self.liga[(div, st)] = (lm[0] + ALFA_LIGA * (xh - lm[0]), lm[1] + ALFA_LIGA * (xa - lm[1]))
        for eq in (h, a):
            self.n_eq[(div, eq)] = self.n_eq.get((div, eq), 0) + 1
        tot_c, tot_k = r.TH + r.TA, r.HC + r.AC
        ref = _norm_arbitro(getattr(r, "Referee", None))
        if ref and pd.notna(tot_c):
            lm = self.liga_media(div, "cards")
            ratio = tot_c / (lm[0] + lm[1])
            s, n = self.arb.get((div, ref), (0.0, 0))
            self.arb[(div, ref)] = (s + ratio, n + 1)
            for eq in (h, a):
                s, n = self.arb_eq.get((div, ref, eq), (0.0, 0))
                self.arb_eq[(div, ref, eq)] = (s + ratio, n + 1)
        par = (div, frozenset((h, a)))
        hc, hcn, hk, _ = self.h2h.get(par, (0.0, 0.0, 0, None))
        if pd.notna(tot_c) and esperado_cards > 0:
            # media "olvidadiza": los últimos ~6 enfrentamientos son los que cuentan
            dec = 0.85
            self.h2h[par] = (hc * dec + tot_c / esperado_cards, hcn * dec + tot_k / esperado_corners,
                             hk * dec + 1, r.Date)


def construir(df, nuevos=None):
    """Variables de cada partido (y de los `nuevos`, al final) usando solo lo anterior."""
    est, filas = Estado(), []
    for r in df.itertuples(index=False):
        v = est.variables(r)
        filas.append(v)
        # lo "esperado" para el h2h: media de equipos sin árbitro ni rivalidad
        exp_c = v["lg_cards"] * np.exp(0.5 * (v["cards_hf"] + v["cards_ac"] + v["cards_af"] + v["cards_hc"]) / 2)
        exp_k = v["lg_corners"] * np.exp(0.5 * (v["corners_hf"] + v["corners_ac"] + v["corners_af"] + v["corners_hc"]) / 2)
        est.actualizar(r, exp_c, exp_k)
    X = pd.DataFrame(filas, index=df.index)
    Xn = None
    if nuevos is not None:
        Xn = pd.DataFrame([est.variables(r) for r in nuevos.itertuples(index=False)], index=nuevos.index)
    return X, Xn, est


def matriz(X, objetivo, con_arbitro=True, con_rivalidad=True):
    """Variables del modelo (logaritmos para que la regresión de Poisson sea multiplicativa)."""
    st = "cards" if "tarj" in objetivo else "corners"
    M = pd.DataFrame(index=X.index)
    lado = objetivo.split("_")[-1] if objetivo.count("_") else "total"
    M["off"] = np.log(X[f"lg_{st}"] / (2 if lado != "total" else 1))
    for s in ("cards", "corners", "fouls", "shots"):
        for k in ("hf", "hc", "af", "ac"):
            M[f"{s}_{k}"] = X[f"{s}_{k}"]
    M["nuevo"] = X["nuevo_h"] + X["nuevo_a"]
    ph, pa = X["p_h"].fillna(0.45), X["p_a"].fillna(0.30)
    M["igualdad"] = 1 - (ph - pa).abs()
    M["fav_local"] = ph - pa
    M["p_o25"] = X["p_o25"].fillna(0.5) - 0.5
    M["sin_cuotas"] = X["p_h"].isna().astype(float)
    if con_arbitro:
        M["log_arb"] = np.log(X["arb_fac"])
        M["log_arb_eq"] = np.log(X["arb_eq_fac"])
        M["con_arb"] = X["con_arb"]
    if con_rivalidad:
        M["derbi"] = X["derbi"]
        M["log_h2h_c"] = np.log(X["h2h_cards"])
        M["log_h2h_k"] = np.log(X["h2h_corners"])
    return M


OBJETIVOS = {
    "tarjetas": lambda d: d["TH"] + d["TA"],
    "corners": lambda d: d["HC"] + d["AC"],
    "tarjetas_local": lambda d: d["TH"], "tarjetas_visitante": lambda d: d["TA"],
    "corners_local": lambda d: d["HC"], "corners_visitante": lambda d: d["AC"],
}
# Líneas que Winamax suele ofrecer en córners (según sebas): total "Más/Menos de 7,5" y por
# equipo "Más de 2,5". En esos mercados se informa siempre de la línea, cumpla o no el 80 %.
LINEAS_WINAMAX = {"corners": ([7.5], ("mas", "menos")), "corners_local": ([2.5], ("mas",)),
                  "corners_visitante": ([2.5], ("mas",))}
LINEAS = {"tarjetas": [2.5, 3.5, 4.5, 5.5, 6.5], "corners": [6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5],
          "tarjetas_local": [0.5, 1.5, 2.5, 3.5], "tarjetas_visitante": [0.5, 1.5, 2.5, 3.5],
          "corners_local": [2.5, 3.5, 4.5, 5.5, 6.5], "corners_visitante": [1.5, 2.5, 3.5, 4.5, 5.5]}


class Modelo:
    def __init__(self, objetivo, **kw):
        self.objetivo, self.kw = objetivo, kw

    def fit(self, X, y, div):
        M = matriz(X, self.objetivo, **self.kw)
        off = M.pop("off")
        D = pd.get_dummies(div, prefix="liga", dtype=float)
        self.cols_liga = list(D.columns)
        Z = pd.concat([M, D], axis=1)
        self.cols = list(Z.columns)
        # la regresión de Poisson de sklearn no tiene offset: se modela y/media_liga
        self.glm = PoissonRegressor(alpha=1e-4, max_iter=1000)
        self.glm.fit(Z, y / np.exp(off), sample_weight=np.exp(off))
        mu = self.predict(X, div)
        # dispersión de la binomial negativa por liga (en LaLiga y la Bundesliga las
        # tarjetas varían más que en la Serie A: con una k común salían sobreconfiadas)
        self.k_liga = {}
        for d in pd.unique(div):
            m = (div == d).to_numpy()
            yy, mm = np.asarray(y)[m], mu[m]
            exceso = ((yy - mm) ** 2 - mm).mean()
            self.k_liga[d] = float(np.clip((mm ** 2).mean() / exceso, 2, 1000)) if exceso > 0 else 1000.0
        exceso = ((np.asarray(y) - mu) ** 2 - mu).mean()
        self.k = float(np.clip((mu ** 2).mean() / exceso, 2, 1000)) if exceso > 0 else 1000.0
        return self

    def k_de(self, div):
        return np.array([self.k_liga.get(d, self.k) for d in div], float)

    def predict(self, X, div):
        M = matriz(X, self.objetivo, **self.kw)
        off = M.pop("off")
        D = pd.get_dummies(div, prefix="liga", dtype=float).reindex(columns=self.cols_liga, fill_value=0)
        Z = pd.concat([M, D], axis=1)[self.cols]
        return self.glm.predict(Z) * np.exp(off.to_numpy())

    def coeficientes(self):
        return pd.Series(self.glm.coef_, index=self.cols)


def prob_mas_de(mu, k, linea):
    mu = np.asarray(mu, float)
    p = k / (k + mu)
    return 1 - nbinom.cdf(np.floor(linea), k, p)


# --------------------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------------------
def _wilson_inf(p, n, z=1.96):
    """Límite inferior del intervalo de Wilson para una proporción observada p en n casos."""
    c = p + z * z / (2 * n)
    return (c - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def _logloss(p, o):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(o * np.log(p) + (1 - o) * np.log(1 - p)).mean())


def backtest(desde=DESDE):
    df = cargar()
    X, _, _ = construir(df)
    ok = (df["Season"] >= "1718")   # la primera temporada solo calienta las medias
    temporadas = sorted(s for s in df["Season"].unique() if s >= desde)
    variantes = {"completo": {}, "sin_arbitro": {"con_arbitro": False}, "sin_rivalidad": {"con_rivalidad": False},
                 "solo_equipos": {"con_arbitro": False, "con_rivalidad": False}}
    filas, preds = [], []
    for obj, f in OBJETIVOS.items():
        y_all = f(df)
        for temp in temporadas:
            tr = ok & (df["Season"] < temp) & y_all.notna()
            te = (df["Season"] == temp) & y_all.notna()
            if te.sum() == 0:
                continue
            out = pd.DataFrame({"Div": df.loc[te, "Div"], "Season": temp, "Date": df.loc[te, "Date"],
                                "HomeTeam": df.loc[te, "HomeTeam"], "AwayTeam": df.loc[te, "AwayTeam"],
                                "Referee": df.loc[te, "Referee"], "derbi": X.loc[te, "derbi"],
                                "objetivo": obj, "y": y_all[te]})
            for nom, kw in variantes.items():
                m = Modelo(obj, **kw).fit(X[tr], y_all[tr], df.loc[tr, "Div"])
                out[f"mu_{nom}"] = m.predict(X[te], df.loc[te, "Div"])
                out[f"k_{nom}"] = m.k_de(df.loc[te, "Div"])
            # referencia: media de la liga en la temporada anterior
            lm = y_all[tr].groupby(df.loc[tr, "Div"]).apply(lambda s: s.iloc[-380:].mean())
            out["mu_media_liga"] = df.loc[te, "Div"].map(lm).to_numpy()
            out["k_media_liga"] = out["k_solo_equipos"]
            preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    for obj in OBJETIVOS:
        Po = P[P["objetivo"] == obj]
        for linea in LINEAS[obj]:
            o = (Po["y"] > linea).to_numpy(float)
            fila = {"objetivo": obj, "linea": linea, "partidos": len(Po), "freq_mas": round(100 * o.mean(), 1)}
            for nom in list(variantes) + ["media_liga"]:
                p = prob_mas_de(Po[f"mu_{nom}"], Po[f"k_{nom}"].to_numpy(), linea)
                fila[f"ll_{nom}"] = round(_logloss(p, o), 4)
            p = prob_mas_de(Po["mu_completo"], Po["k_completo"].to_numpy(), linea)
            for lado, pl, ol in (("mas", p, o), ("menos", 1 - p, 1 - o)):
                sel = pl >= UMBRAL
                fila[f"sel_{lado}"] = int(sel.sum())
                fila[f"prob_{lado}"] = round(100 * pl[sel].mean(), 1) if sel.any() else np.nan
                fila[f"acierto_{lado}"] = round(100 * ol[sel].mean(), 1) if sel.any() else np.nan
            filas.append(fila)
    return pd.DataFrame(filas), P


def calibracion(P):
    """Acierto real por tramo de probabilidad para las selecciones de >= 80 % (ambos lados)."""
    filas = []
    for obj in OBJETIVOS:
        Po = P[P["objetivo"] == obj]
        for linea in LINEAS[obj]:
            p = prob_mas_de(Po["mu_completo"], Po["k_completo"].to_numpy(), linea)
            o = (Po["y"] > linea).to_numpy(float)
            for pl, ol, lado in ((p, o, "mas"), (1 - p, 1 - o, "menos")):
                for lo, hi in ((0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)):
                    s = (pl >= lo) & (pl < hi)
                    if s.sum():
                        filas.append({"objetivo": obj, "linea": linea, "lado": lado, "tramo": f"{int(lo*100)}-{min(100,int(hi*100))}",
                                      "n": int(s.sum()), "prob_media": pl[s].mean(), "acierto": ol[s].mean()})
    C = pd.DataFrame(filas)
    calibracion.por_linea = C
    # por tramo agregando líneas (más estable)
    g = C.assign(ap=C["acierto"] * C["n"], pp=C["prob_media"] * C["n"]).groupby(["objetivo", "lado", "tramo"])
    A = g.agg(n=("n", "sum"), ap=("ap", "sum"), pp=("pp", "sum")).reset_index()
    A["prob_media"] = (100 * A["pp"] / A["n"]).round(1)
    A["acierto_real"] = (100 * A["ap"] / A["n"]).round(1)
    A["cuota_minima"] = (100 / A["acierto_real"]).round(2)
    return A.drop(columns=["ap", "pp"])


def lineas_winamax(P):
    """Backtest de las líneas de córners de Winamax por tramo de probabilidad del modelo."""
    filas = []
    for obj, (lineas, lados) in LINEAS_WINAMAX.items():
        Po = P[P["objetivo"] == obj]
        for linea in lineas:
            p = prob_mas_de(Po["mu_completo"], Po["k_completo"].to_numpy(), linea)
            o = (Po["y"] > linea).to_numpy(float)
            for lado in lados:
                pl, ol = (p, o) if lado == "mas" else (1 - p, 1 - o)
                for lo, hi in ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .85), (.85, .9), (.9, 1.01)):
                    m = (pl >= lo) & (pl < hi)
                    if m.sum():
                        filas.append({"mercado": obj, "seleccion": _texto_linea(lado, linea, "córners"),
                                      "tramo_modelo": f"{int(lo*100)}-{min(100, int(hi*100))}", "partidos": int(m.sum()),
                                      "prob_media": round(100 * pl[m].mean(), 1), "acierto_real": round(100 * ol[m].mean(), 1),
                                      "cuota_minima": round(1 / ol[m].mean(), 2) if ol[m].mean() > 0 else np.nan})
                filas.append({"mercado": obj, "seleccion": _texto_linea(lado, linea, "córners"), "tramo_modelo": "todos",
                              "partidos": len(pl), "prob_media": round(100 * pl.mean(), 1),
                              "acierto_real": round(100 * ol.mean(), 1), "cuota_minima": round(1 / ol.mean(), 2)})
    return pd.DataFrame(filas)


def efecto_arbitro(P):
    """Premier: ¿mejoran las predicciones de tarjetas los partidos con árbitro de historial largo?"""
    Pe = P[(P["objetivo"] == "tarjetas") & (P["Div"] == "E0")]
    filas = []
    for linea in LINEAS["tarjetas"]:
        o = (Pe["y"] > linea).to_numpy(float)
        f = {"linea": linea, "partidos": len(Pe)}
        for nom in ("completo", "sin_arbitro", "solo_equipos", "media_liga"):
            f[nom] = round(_logloss(prob_mas_de(Pe[f"mu_{nom}"], Pe[f"k_{nom}"].to_numpy(), linea), o), 4)
        filas.append(f)
    return pd.DataFrame(filas)


def efecto_derbi(P):
    Pt = P[P["objetivo"].isin(["tarjetas", "corners"])]
    return Pt.groupby(["objetivo", "derbi"]).agg(partidos=("y", "size"), real=("y", "mean"),
                                                 modelo=("mu_completo", "mean"),
                                                 solo_equipos=("mu_solo_equipos", "mean")).round(2).reset_index()


# --------------------------------------------------------------------------------------
# Predicción y selecciones con justificación (lenguaje Winamax)
# --------------------------------------------------------------------------------------
def _fmt(x):
    return f"{x:.1f}".replace(".", ",")


def _texto_linea(lado, linea, que):
    return f"{'Más' if lado == 'mas' else 'Menos'} de {_fmt(linea)} {que}"


def _mercado(obj, local, visit):
    return {"tarjetas": ("Número total de tarjetas", "tarjetas"), "corners": ("Número total de córners", "córners"),
            "tarjetas_local": (f"Tarjetas de {local}", "tarjetas"), "tarjetas_visitante": (f"Tarjetas de {visit}", "tarjetas"),
            "corners_local": (f"Córners de {local}", "córners"), "corners_visitante": (f"Córners de {visit}", "córners")}[obj]


def entrenar_todo(df, X):
    ok = df["Season"] >= "1718"
    modelos = {}
    for obj, f in OBJETIVOS.items():
        y = f(df)
        m = ok & y.notna()
        modelos[obj] = Modelo(obj).fit(X[m], y[m], df.loc[m, "Div"])
    return modelos


def historial(df, div, eq, n=10):
    g = df[(df["Div"] == div) & ((df["HomeTeam"] == eq) | (df["AwayTeam"] == eq))].tail(n)
    propias = np.where(g["HomeTeam"] == eq, g["TH"], g["TA"])
    rival = np.where(g["HomeTeam"] == eq, g["TA"], g["TH"])
    ck = np.where(g["HomeTeam"] == eq, g["HC"], g["AC"])
    ckc = np.where(g["HomeTeam"] == eq, g["AC"], g["HC"])
    return {"n": len(g), "tarj": propias.mean(), "tarj_tot": (propias + rival).mean(),
            "corn": ck.mean(), "corn_tot": (ck + ckc).mean(), "ultima": g["Date"].max(), "temp": g["Season"].iloc[-1] if len(g) else None}


def justificar(df, est, r, v, obj, mu, lado, linea, prob):
    div, h, a = r.Div, r.HomeTeam, r.AwayTeam
    hh, ha = historial(df, div, h), historial(df, div, a)
    if "tarj" in obj:
        partes = [f"modelo {_fmt(mu)} tarjetas esperadas",
                  f"{h} {_fmt(hh['tarj'])} propias/partido y {_fmt(hh['tarj_tot'])} en total (últ. {hh['n']})",
                  f"{a} {_fmt(ha['tarj'])} propias/partido y {_fmt(ha['tarj_tot'])} en total (últ. {ha['n']})",
                  f"media de la liga {_fmt(v['lg_cards'])}"]
        if v["con_arb"]:
            nombre = r.Referee if isinstance(r.Referee, str) else "designado (media a mano)"
            partes.append(f"árbitro {nombre}: {round(100 * (v['arb_fac'] - 1)):+d} % de tarjetas frente a la media "
                          f"({int(v['arb_n'])} partidos" + (f"; {int(v['arb_eq_n'])} con estos equipos)" if v['arb_eq_n'] else ")"))
        else:
            partes.append("árbitro sin datos: se usa la media de la liga")
    else:
        partes = [f"modelo {_fmt(mu)} córners esperados",
                  f"{h} {_fmt(hh['corn'])} a favor/partido y {_fmt(hh['corn_tot'])} en total (últ. {hh['n']})",
                  f"{a} {_fmt(ha['corn'])} a favor/partido y {_fmt(ha['corn_tot'])} en total (últ. {ha['n']})",
                  f"media de la liga {_fmt(v['lg_corners'])}"]
    if v["derbi"]:
        partes.append("derbi/clásico")
    if v["h2h_n"] >= 1:
        fac = v["h2h_cards"] if "tarj" in obj else v["h2h_corners"]
        partes.append(f"enfrentamientos directos: {round(100 * (fac - 1)):+d} % frente a lo esperado")
    viejo = [x for x in (hh, ha) if x["ultima"] is not pd.NaT and x["ultima"] < pd.Timestamp("2026-08-01")]
    if viejo:
        partes.append("ojo: datos de equipo de la temporada pasada (football-data aún no trae 2026/27 de esta liga)")
    return "; ".join(partes)


def predecir(ruta, umbral=UMBRAL, calib=None):
    df = cargar()
    nuevos = pd.read_csv(ruta)
    ren = {"Local": "HomeTeam", "Visitante": "AwayTeam", "Arbitro": "Referee", "CuotaL": "cH", "CuotaX": "cD",
           "CuotaV": "cA", "CuotaMas25": "cO"}
    nuevos = nuevos.rename(columns=ren)
    from fuentes import TraductorEquipos
    tr = TraductorEquipos()
    nuevos["HomeTeam"] = [tr(x, d) for x, d in zip(nuevos["HomeTeam"], nuevos["Div"])]
    nuevos["AwayTeam"] = [tr(x, d) for x, d in zip(nuevos["AwayTeam"], nuevos["Div"])]
    for c in ["Referee", "cH", "cD", "cA", "cO", "cU"]:
        if c not in nuevos.columns:
            nuevos[c] = np.nan
    if nuevos["cO"].notna().any() and nuevos["cU"].isna().all():
        # sin cuota de menos: se asume un margen del 5 %
        nuevos["cU"] = 1 / (1.05 - 1 / nuevos["cO"])
    nuevos["Date"] = pd.Timestamp.today().normalize()
    X, Xn, est = construir(df, nuevos)
    # árbitro sin historial en los datos (fuera de la Premier): se puede pasar a mano su media
    # de tarjetas por partido esta temporada (Arbitro_media) y los partidos que lleva (Arbitro_partidos)
    if {"Arbitro_media", "Arbitro_partidos"} <= set(nuevos.columns):
        for i in Xn.index:
            med, n = nuevos.at[i, "Arbitro_media"], nuevos.at[i, "Arbitro_partidos"]
            if pd.notna(med) and pd.notna(n) and Xn.at[i, "arb_n"] < n:
                ratio = med / Xn.at[i, "lg_cards"]
                Xn.at[i, "arb_fac"] = (ratio * n + M_ARBITRO) / (n + M_ARBITRO)
                Xn.at[i, "arb_n"], Xn.at[i, "con_arb"] = int(n), 1.0
    modelos = entrenar_todo(df, X)
    if calib is None:
        rc = os.path.join(RAIZ, "resultados", "tarjetas_corners", "calibracion.csv")
        calib = pd.read_csv(rc) if os.path.exists(rc) else None
    rl = os.path.join(RAIZ, "resultados", "tarjetas_corners", "calibracion_lineas.csv")
    calib_l = pd.read_csv(rl) if os.path.exists(rl) else None
    filas = []
    for i, r in enumerate(nuevos.itertuples(index=False)):
        v = Xn.iloc[i]
        for obj, m in modelos.items():
            mu = float(m.predict(Xn.iloc[[i]], pd.Series([r.Div], index=[Xn.index[i]]))[0])
            mercado, que = _mercado(obj, r.HomeTeam, r.AwayTeam)
            fija = obj in LINEAS_WINAMAX
            lineas, lados = LINEAS_WINAMAX.get(obj, (LINEAS[obj], ("mas", "menos")))
            for linea in lineas:
                p = float(prob_mas_de(mu, m.k_liga.get(r.Div, m.k), linea))
                for lado, pl in (("mas", p), ("menos", 1 - p)):
                    if lado not in lados or (pl < umbral and not fija):
                        continue
                    real, n_tramo = np.nan, 0
                    tramo = next((t for t, lo, hi in (("80-85", .8, .85), ("85-90", .85, .9), ("90-95", .9, .95), ("95-100", .95, 1.01)) if lo <= pl < hi), None)
                    # primero la calibración de esa línea exacta; si hay pocos casos, la del mercado
                    if calib_l is not None and tramo:
                        c = calib_l[(calib_l["objetivo"] == obj) & (calib_l["linea"] == linea) & (calib_l["lado"] == lado) & (calib_l["tramo"] == tramo)]
                        if len(c) and c["n"].iloc[0] >= 100:
                            real, n_tramo = float(c["acierto"].iloc[0]) / 100, int(c["n"].iloc[0])
                    if calib is not None and tramo and not np.isfinite(real):
                        c = calib[(calib["objetivo"] == obj) & (calib["lado"] == lado) & (calib["tramo"] == tramo)]
                        if len(c) and c["n"].iloc[0] >= 30:
                            real, n_tramo = float(c["acierto_real"].iloc[0]) / 100, int(c["n"].iloc[0])
                    filas.append({"Liga": LIGAS.get(r.Div, r.Div), "Partido": f"{r.HomeTeam} - {r.AwayTeam}",
                                  "Mercado": mercado, "Selección": _texto_linea(lado, linea, que),
                                  "Prob_modelo_%": round(100 * pl, 1),
                                  "Acierto_histórico_tramo_%": round(100 * real, 1) if np.isfinite(real) else np.nan,
                                  "Cuota_mínima": round(1 / (real if np.isfinite(real) else pl), 2),
                                  # cuota con margen de seguridad: límite inferior (95 %) del acierto
                                  # histórico, que es lo que pide un tipster antes de entrar
                                  "Cuota_mínima_segura": round(1 / _wilson_inf(real, n_tramo), 2) if n_tramo else np.nan,
                                  "Cumple_80": "sí" if (real if np.isfinite(real) else pl) >= umbral else "no",
                                  "Justificación": justificar(df, est, r, v, obj, mu, lado, linea, pl)})
    S = pd.DataFrame(filas)
    if len(S):
        # se queda con la línea más exigente que siga por encima del umbral (la de mejor cuota)
        S["_p"] = S["Acierto_histórico_tramo_%"].fillna(S["Prob_modelo_%"])
        S = S[(S["_p"] >= 100 * umbral) | S["Mercado"].str.startswith(("Número total de córners", "Córners de"))]
        S = S.sort_values("_p").groupby(["Partido", "Mercado", S["Selección"].str.split().str[0]]).head(1)
        S = S.drop(columns="_p").sort_values(["Partido", "Mercado"]).reset_index(drop=True)
    return S


def main():
    out = os.path.join(RAIZ, "resultados", "tarjetas_corners")
    os.makedirs(out, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[1] == "predecir":
        S = predecir(sys.argv[2])
        nombre = "selecciones_" + os.path.basename(sys.argv[2]).replace("ejemplo_partidos", "ejemplo")
        S.to_csv(os.path.join(out, nombre), index=False)
        with pd.option_context("display.width", 250, "display.max_colwidth", 200, "display.max_rows", 500):
            print(S.to_string(index=False))
        return
    R, P = backtest()
    C = calibracion(P)
    R.to_csv(os.path.join(out, "backtest.csv"), index=False)
    C.to_csv(os.path.join(out, "calibracion.csv"), index=False)
    L = calibracion.por_linea.copy()
    L["prob_media"], L["acierto"] = (100 * L["prob_media"]).round(1), (100 * L["acierto"]).round(1)
    L.to_csv(os.path.join(out, "calibracion_lineas.csv"), index=False)
    lineas_winamax(P).to_csv(os.path.join(out, "lineas_winamax_corners.csv"), index=False)
    efecto_arbitro(P).to_csv(os.path.join(out, "efecto_arbitro_premier.csv"), index=False)
    efecto_derbi(P).to_csv(os.path.join(out, "efecto_derbis.csv"), index=False)
    df = cargar()
    X, _, est = construir(df)
    arb = pd.DataFrame([{"liga": d, "arbitro": a, "partidos": n, "tarjetas_vs_media_%": round(100 * (s / n - 1), 1),
                         "factor_encogido": round((s + M_ARBITRO) / (n + M_ARBITRO), 3)}
                        for (d, a), (s, n) in est.arb.items() if n >= 20]).sort_values("factor_encogido", ascending=False)
    arb.to_csv(os.path.join(out, "arbitros.csv"), index=False)
    coefs = pd.DataFrame({obj: m.coeficientes() for obj, m in entrenar_todo(df, X).items()}).round(3)
    coefs.to_csv(os.path.join(out, "coeficientes.csv"))
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 50):
        print(R.to_string(index=False)); print(); print(C.to_string(index=False)); print()
        print(efecto_arbitro(P).to_string(index=False)); print(); print(efecto_derbi(P).to_string(index=False))
        print(); print(coefs.to_string())


if __name__ == "__main__":
    main()
