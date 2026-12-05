"""Total de goles esperado para el Montecarlo de mercados.

Backtest (experimentos_xg.py, 2019/20-2025/26, 5 ligas): el total de goles
que mejor predice marcador exacto, más/menos 2,5, ambos marcan y "gana por
2 o más" es, por este orden:
  1. el que sale de las cuotas de Más/Menos (la casa ya sabe mucho de goles),
  2. un Poisson con xG (si no hay cuotas de goles),
  3. el Dixon-Coles que se usaba antes.
Este módulo da el total en ese orden de preferencia.
"""
import os

import joblib
import numpy as np
from scipy.optimize import minimize_scalar

import montecarlo as mc

RAIZ = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(RAIZ, "resultados", "xg", "modelo_goles_xg.joblib")


def _p_mas(total, linea, rho=-0.08, reparto=0.55):
    m = mc.matriz_dc(total * reparto, total * (1 - reparto), rho)
    g = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    return m[g > linea].sum()


def total_desde_cuotas(lineas, rho=-0.08):
    """lineas: {2.5: (cuota_mas, cuota_menos), ...}. Quita el margen de cada línea
    y busca el total de goles que mejor encaja con todas a la vez."""
    obj = []
    for linea, (c_mas, c_menos) in lineas.items():
        if c_mas and c_menos and c_mas > 1 and c_menos > 1:
            p = (1 / c_mas) / (1 / c_mas + 1 / c_menos)
            obj.append((float(linea), p))
    if not obj:
        return None
    r = minimize_scalar(lambda t: sum((_p_mas(t, l, rho) - p) ** 2 for l, p in obj),
                        bounds=(0.3, 8.0), method="bounded")
    return float(r.x)


def lineas_de_tabla(cuotas_partido):
    """De la tabla de cuotas de Winamax (Mercado, Apuesta, Cuota) a {línea: (más, menos)}."""
    t = cuotas_partido[cuotas_partido["Mercado"] == "Goles totales"]
    out = {}
    for ap, c in zip(t["Apuesta"], t["Cuota"]):
        partes = str(ap).replace(",", ".").split()
        try:
            linea = float(partes[-1])
        except ValueError:
            continue
        mas, menos = out.get(linea, (None, None))
        if partes[0].lower().startswith("más") or partes[0].lower().startswith("mas"):
            mas = float(c)
        else:
            menos = float(c)
        out[linea] = (mas, menos)
    return out


def cargar_modelo():
    return joblib.load(MODELO) if os.path.exists(MODELO) else None


def total_xg(fila, modelo=None):
    """Goles esperados (local + visitante) del Poisson con xG, o None si falta algo."""
    modelo = modelo or cargar_modelo()
    if modelo is None:
        return None
    feats, m_local, m_visit = modelo
    x = fila.reindex(feats).to_frame().T.astype(float)
    if x[[c for c in feats if c.startswith("xgf")]].isna().all(axis=None):
        return None
    return float(m_local.predict(x)[0] + m_visit.predict(x)[0])


def total_goles(fila, cuotas_partido=None, total_dc=None, modelo=None):
    """Devuelve (total, fuente) con la mejor fuente disponible."""
    if cuotas_partido is not None and len(cuotas_partido):
        t = total_desde_cuotas(lineas_de_tabla(cuotas_partido))
        if t is not None:
            return t, "cuotas de goles"
    t = total_xg(fila, modelo)
    if t is not None:
        return t, "Poisson con xG"
    return total_dc, "Dixon-Coles"
