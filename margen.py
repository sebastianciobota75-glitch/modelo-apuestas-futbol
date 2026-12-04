"""Métodos para quitar el margen (overround) de las cuotas y obtener probabilidades "justas".

- proporcional: divide cada 1/cuota por la suma (el más simple).
- shin: modelo de Shin (1993), supone que parte del dinero viene de apostadores con
  información privilegiada; corrige el sesgo favorito-sorpresa (favourite-longshot bias).
- potencia: busca k tal que sum((1/cuota)^k) = 1; también corrige ese sesgo.
"""
import numpy as np
from scipy.optimize import brentq


def proporcional(cuotas):
    inv = 1 / np.asarray(cuotas, dtype=float)
    return inv / inv.sum(axis=-1, keepdims=True)


def _shin_fila(inv):
    s = inv.sum()
    def suma(z):
        return (np.sqrt(z ** 2 + 4 * (1 - z) * inv ** 2 / s) - z).sum() / (2 * (1 - z)) - 1
    try:
        z = brentq(suma, 0, 0.4)
    except ValueError:
        return inv / s
    p = (np.sqrt(z ** 2 + 4 * (1 - z) * inv ** 2 / s) - z) / (2 * (1 - z))
    return p / p.sum()


def shin(cuotas):
    inv = 1 / np.atleast_2d(np.asarray(cuotas, dtype=float))
    out = np.full_like(inv, np.nan)
    ok = np.isfinite(inv).all(axis=1)
    out[ok] = np.array([_shin_fila(f) for f in inv[ok]]) if ok.any() else out[ok]
    return out


def _potencia_fila(inv):
    try:
        k = brentq(lambda k: (inv ** k).sum() - 1, 1, 3)
    except ValueError:
        return inv / inv.sum()
    return inv ** k


def potencia(cuotas):
    inv = 1 / np.atleast_2d(np.asarray(cuotas, dtype=float))
    out = np.full_like(inv, np.nan)
    ok = np.isfinite(inv).all(axis=1)
    out[ok] = np.array([_potencia_fila(f) for f in inv[ok]]) if ok.any() else out[ok]
    return out


METODOS = {"proporcional": proporcional, "shin": shin, "potencia": potencia}
